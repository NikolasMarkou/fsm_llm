"""
Tests for ``fsm_llm.core.definitions.schema``: the field-introduction registry.

The registry is proven complete by WALKING the annotations reachable from
``FSMDefinition`` (not by a hand list), so a new field or a new nested model
that is not registered fails here. Every definition below declares its version
explicitly, except in ``TestDefaultVersion``, the only class that reads the
default version.
"""

import contextlib
import json
import os
import stat
import sys
import typing
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm.core.definitions import (
    CallApplication,
    CallChoose,
    CallStateConfig,
    CallTargetsFrom,
    ClassificationExtractionConfig,
    ContextScope,
    FieldExtractionConfig,
    FSMDefinition,
    IntentDefinition,
    LLMStateConfig,
    ParallelMap,
    ParallelStateConfig,
    Role,
    State,
    StateResult,
    SynthesizeConfig,
    Transition,
    TransitionCondition,
    WaitStateConfig,
)
from fsm_llm.core.definitions.schema import (
    FIELD_VERSIONS,
    SCHEMA_VERSION_DEFAULT,
    SchemaFinding,
    newer_fields,
    parse_version,
)
from tests.conftest import posix_only, skip_if_root, symlink_or_skip

REGISTERED_MODELS = {
    FSMDefinition,
    State,
    Transition,
    TransitionCondition,
    FieldExtractionConfig,
    ClassificationExtractionConfig,
    IntentDefinition,
    ContextScope,
    LLMStateConfig,
    SynthesizeConfig,
    CallStateConfig,
    CallApplication,
    CallChoose,
    CallTargetsFrom,
    ParallelMap,
    ParallelStateConfig,
    WaitStateConfig,
    Role,
    StateResult,
}


def _models_in(annotation: Any) -> set[type[BaseModel]]:
    """Every BaseModel class named anywhere inside a type annotation."""
    found: set[type[BaseModel]] = set()
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        found.add(annotation)
    for arg in typing.get_args(annotation):
        found |= _models_in(arg)
    return found


def _reachable(root: type[BaseModel]) -> set[type[BaseModel]]:
    seen: set[type[BaseModel]] = set()
    pending = [root]
    while pending:
        model = pending.pop()
        if model in seen:
            continue
        seen.add(model)
        for field in model.model_fields.values():
            pending.extend(_models_in(field.annotation))
    return seen


def _state(state_id: str, **extra: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "id": state_id,
        "description": "d",
        "purpose": "p",
    }
    state.update(extra)
    return state


def _definition(version: str, **states: dict[str, Any]) -> FSMDefinition:
    """A loadable definition declaring `version`, with the given extra states.

    `start` always exists and points at `end`; every extra state is reachable
    from `start`, so the loader's reachability check passes.
    """
    all_states: dict[str, Any] = {
        "start": _state(
            "start",
            transitions=[
                {"target_state": name, "description": "go", "priority": i}
                for i, name in enumerate(["end", *states], start=1)
            ],
        ),
        "end": {"id": "end", "description": "d", "purpose": "p"},
    }
    all_states.update(states)
    return FSMDefinition(
        name="Registry",
        description="d",
        initial_state="start",
        version=version,
        states=all_states,
    )


def _synthesize_state(state_id: str = "solve") -> dict[str, Any]:
    return _state(
        state_id,
        synthesize={
            "goal": "Book a table",
            "inputs": ["topic"],
            "return_keys": ["answer"],
            "on_failure": "end",
        },
        transitions=[
            {
                "target_state": "end",
                "description": "failed or aborted",
                "conditions": [
                    {
                        "description": "status failed or aborted",
                        "requires_context_keys": ["synthesis_result"],
                        "logic": {
                            "in": [
                                {"var": "synthesis_result.status"},
                                ["failed", "aborted"],
                            ]
                        },
                    }
                ],
            }
        ],
    )


def _call_state(state_id: str = "work") -> dict[str, Any]:
    return _state(
        state_id,
        call={"target": "reasoning.analytical", "on_failure": "end"},
        transitions=[
            {
                "target_state": "end",
                "description": "failed or aborted",
                "conditions": [
                    {
                        "description": "status failed or aborted",
                        "requires_context_keys": ["call_result"],
                        "logic": {
                            "in": [{"var": "call_result.status"}, ["failed", "aborted"]]
                        },
                    }
                ],
            }
        ],
    )


def _found(definition: FSMDefinition) -> set[tuple[str, str, str | None]]:
    return {(f.model, f.field, f.state_id) for f in newer_fields(definition)}


class TestRegistryCompleteness:
    def test_the_reachable_models_are_exactly_the_registered_ones(self):
        # A model reachable from FSMDefinition fails here until it is
        # registered (and added to REGISTERED_MODELS above).
        assert _reachable(FSMDefinition) == REGISTERED_MODELS

    def test_every_field_of_every_reachable_model_is_registered(self):
        expected = {
            f"{model.__name__}.{name}"
            for model in _reachable(FSMDefinition)
            for name in model.model_fields
        }
        assert expected - set(FIELD_VERSIONS) == set()

    def test_no_registry_entry_is_stale(self):
        expected = {
            f"{model.__name__}.{name}"
            for model in _reachable(FSMDefinition)
            for name in model.model_fields
        }
        assert set(FIELD_VERSIONS) - expected == set()

    def test_every_version_parses_and_is_at_most_the_default(self):
        default = parse_version(SCHEMA_VERSION_DEFAULT)
        assert default is not None
        for key, version in FIELD_VERSIONS.items():
            parsed = parse_version(version)
            assert parsed is not None, key
            assert parsed <= default, key

    def test_the_inherited_classification_fields_are_registered(self):
        # ClassificationExtractionConfig inherits from ClassificationSchema;
        # the inherited names are part of its own model_fields.
        for name in ("intents", "fallback_intent", "confidence_threshold"):
            assert f"ClassificationExtractionConfig.{name}" in FIELD_VERSIONS


class TestRegistryTiers:
    def test_tier_pin(self, subtests):
        for key, version in [
            ("State.set", "5.0"),
            ("State.clear", "5.0"),
            ("State.say", "5.0"),
            ("State.result", "5.0"),
            ("State.origin", "5.0"),
            ("StateResult.status", "5.0"),
            ("StateResult.reason", "5.0"),
            ("FSMDefinition.roles", "4.4"),
            ("State.role", "4.4"),
            ("Role.persona", "4.4"),
            ("Role.max_seconds", "4.4"),
            ("State.call", "4.3"),
            ("CallStateConfig.target", "4.3"),
            ("CallStateConfig.max_seconds", "4.3"),
            ("CallChoose.targets_from", "4.3"),
            ("CallTargetsFrom.capability", "4.3"),
            ("State.synthesize", "4.2"),
            ("SynthesizeConfig.goal", "4.2"),
            ("SynthesizeConfig.min_lifecycle", "4.2"),
            ("FSMDefinition.handler_only_keys", "4.1"),
            ("State.llm", "5.0"),
            ("State.extraction_instructions", "4.1"),
            ("IntentDefinition.name", "4.1"),
            ("Transition.llm_description", "4.0"),
            ("TransitionCondition.evaluation_priority", "4.0"),
            ("State.purpose", "4.0"),
            ("FSMDefinition.version", "4.0"),
            ("Transition.priority", "4.0"),
            ("TransitionCondition.logic", "4.0"),
        ]:
            with subtests.test(key=key, version=version):
                assert FIELD_VERSIONS[key] == version

    def test_every_synthesize_config_field_is_4_2(self):
        names = [k for k in FIELD_VERSIONS if k.startswith("SynthesizeConfig.")]
        assert names
        assert {FIELD_VERSIONS[k] for k in names} == {"4.2"}

    def test_every_call_field_is_4_3(self):
        names = [
            k
            for k in FIELD_VERSIONS
            if k.startswith(("CallStateConfig.", "CallChoose.", "CallTargetsFrom."))
        ]
        assert names
        assert {FIELD_VERSIONS[k] for k in names} == {"4.3"}

    def test_every_parallel_field_is_5_0(self):
        names = [
            k
            for k in FIELD_VERSIONS
            if k.startswith(
                ("ParallelStateConfig.", "ParallelMap.", "CallApplication.")
            )
        ]
        assert names
        assert {FIELD_VERSIONS[k] for k in names} == {"5.0"}
        assert FIELD_VERSIONS["State.parallel"] == "5.0"

    def test_every_wait_field_is_5_0(self):
        """Plan 9ee64bbc step 8: `wait` is a 5.0 field and its model is 5.0 whole (5.0 is
        unreleased, so a definition that omits it keeps its `fsm_id`)."""
        names = [k for k in FIELD_VERSIONS if k.startswith("WaitStateConfig.")]
        assert {k.split(".", 1)[1] for k in names} == set(WaitStateConfig.model_fields)
        assert {FIELD_VERSIONS[k] for k in names} == {"5.0"}
        assert FIELD_VERSIONS["State.wait"] == "5.0"

    def test_every_role_field_is_4_4(self):
        names = [k for k in FIELD_VERSIONS if k.startswith("Role.")]
        assert {k.split(".", 1)[1] for k in names} == set(Role.model_fields)
        assert {FIELD_VERSIONS[k] for k in names} == {"4.4"}
        assert FIELD_VERSIONS["FSMDefinition.roles"] == "4.4"
        assert FIELD_VERSIONS["State.role"] == "4.4"


class TestParseVersion:
    def test_only_exact_major_dot_minor_digits_parse(self, subtests):
        for text, expected in [
            ("4.1", (4, 1)),
            ("4.0", (4, 0)),
            ("3.0", (3, 0)),
            ("10.25", (10, 25)),
            ("4", None),
            ("4.1.1", None),
            ("v4.1", None),
            ("", None),
            (" 4.1", None),
            ("4.1 ", None),
            ("4.x", None),
            ("-4.1", None),
            ("٤.١", None),
        ]:
            with subtests.test(text=text, expected=expected):
                assert parse_version(text) == expected


class TestSchemaFinding:
    def test_message_names_field_versions_and_state(self):
        finding = SchemaFinding("State", "synthesize", "4.2", "4.1", "solve")
        assert "State.synthesize" in finding.message
        assert "4.2" in finding.message
        assert "4.1" in finding.message
        assert "solve" in finding.message

    def test_message_without_a_state_omits_it(self):
        finding = SchemaFinding(
            "FSMDefinition", "handler_only_keys", "4.1", "4.0", None
        )
        assert "FSMDefinition.handler_only_keys" in finding.message
        assert "state" not in finding.message

    def test_a_finding_is_frozen(self):
        finding = SchemaFinding("State", "synthesize", "4.2", "4.1", "solve")
        with pytest.raises(AttributeError):
            finding.field = "other"  # type: ignore[misc]


class TestNewerFields:
    def test_a_4_1_file_using_synthesize_warns(self):
        findings = newer_fields(_definition("4.1", solve=_synthesize_state()))
        assert len(findings) == 1
        finding = findings[0]
        assert (finding.model, finding.field) == ("State", "synthesize")
        assert (finding.introduced, finding.declared) == ("4.2", "4.1")
        assert finding.state_id == "solve"
        assert "State.synthesize" in finding.message
        assert "solve" in finding.message

    def test_the_children_of_a_newer_container_are_not_listed_again(self):
        fields = {
            f.field for f in newer_fields(_definition("4.1", s=_synthesize_state("s")))
        }
        assert fields == {"synthesize"}

    def test_a_4_2_file_is_quiet(self):
        assert newer_fields(_definition("4.2", solve=_synthesize_state())) == ()

    def test_a_4_2_file_using_call_warns_once_and_a_4_3_file_is_quiet(self):
        definition = _definition("4.2", work=_call_state())
        findings = newer_fields(definition)
        assert [
            (f.model, f.field, f.introduced, f.declared, f.state_id) for f in findings
        ] == [("State", "call", "4.3", "4.2", "work")]
        assert newer_fields(_definition("4.3", work=_call_state())) == ()

    def test_a_4_3_file_using_roles_warns_and_a_4_4_file_is_quiet(self):
        def body(version: str) -> dict[str, Any]:
            data = _declared_body(version, with_synthesize=False)
            data["roles"] = {"writer": {"persona": "A poet"}}
            data["states"]["solve"]["role"] = "writer"
            return data

        findings = newer_fields(FSMDefinition(**body("4.3")))
        assert {
            (f.model, f.field, f.introduced, f.declared, f.state_id) for f in findings
        } == {
            ("FSMDefinition", "roles", "4.4", "4.3", None),
            ("State", "role", "4.4", "4.3", "solve"),
        }
        assert newer_fields(FSMDefinition(**body("4.4"))) == ()

    def test_an_unparseable_older_or_newer_declaration_is_quiet(self, subtests):
        for declared in ["3.0", "v4.1", "4", "4.1.1", "9.0", "3.9"]:
            with subtests.test(declared=declared):
                assert (
                    newer_fields(_definition(declared, solve=_synthesize_state())) == ()
                )

    def test_a_4_0_file_using_4_1_fields_warns_for_each(self):
        definition = _definition(
            "4.0",
            a=_state(
                "a",
                extraction_instructions="get x",
                response_instructions="say y",
            ),
        )
        assert _found(definition) == {
            ("State", "extraction_instructions", "a"),
            ("State", "response_instructions", "a"),
        }

    def test_llm_description_and_evaluation_priority_are_4_0_fields(self):
        # Both exist in the 4.0 schema (the 2-pass package at commit 586f412f,
        # version default "4.0"), so an honest 4.0 file using them is quiet.
        definition = _definition(
            "4.0",
            a=_state(
                "a",
                required_context_keys=["x"],
                transitions=[
                    {
                        "target_state": "end",
                        "description": "go",
                        "llm_description": "why",
                        "conditions": [
                            {
                                "description": "c",
                                "evaluation_priority": 5,
                                "logic": {"==": [1, 1]},
                            }
                        ],
                    }
                ],
            ),
        )
        assert newer_fields(definition) == ()

    def test_a_4_0_file_using_only_4_0_fields_is_quiet(self):
        definition = _definition(
            "4.0",
            a=_state(
                "a",
                response_instructions=None,
                required_context_keys=["x"],
                transitions=[{"target_state": "end", "description": "go"}],
            ),
        )
        # `response_instructions` is a 4.1 field: supplied as None it is unused.
        assert newer_fields(definition) == ()

    def test_a_supplied_value_equal_to_the_default_is_not_use(self):
        default_retries = State.model_fields["extraction_retries"].default
        quiet = _state("a", extraction_retries=default_retries)
        quiet["response_instructions"] = None
        definition = _definition("4.0", a=quiet)
        assert ("State", "extraction_retries", "a") not in _found(definition)
        assert ("State", "response_instructions", "a") not in _found(definition)

    def test_a_non_default_value_of_the_same_field_is_use(self):
        default_retries = State.model_fields["extraction_retries"].default
        definition = _definition(
            "4.0", a=_state("a", extraction_retries=default_retries + 1)
        )
        assert ("State", "extraction_retries", "a") in _found(definition)

    def test_a_top_level_field_has_no_state_id(self):
        definition = FSMDefinition(
            name="Top",
            description="d",
            initial_state="end",
            version="4.0",
            handler_only_keys=["secret"],
            states={"end": {"id": "end", "description": "d", "purpose": "p"}},
        )
        assert _found(definition) == {("FSMDefinition", "handler_only_keys", None)}

    def test_the_same_field_in_many_states_is_one_finding_per_state(self):
        definition = _definition(
            "4.0",
            a=_state("a", extraction_instructions="get a"),
            b=_state("b", extraction_instructions="get b"),
        )
        findings = [
            f for f in newer_fields(definition) if f.field == "extraction_instructions"
        ]
        assert sorted(f.state_id for f in findings) == ["a", "b"]

    def test_nested_extraction_models_are_walked(self):
        definition = _definition(
            "4.0",
            a=_state(
                "a",
                field_extractions=[
                    {
                        "field_name": "age",
                        "field_type": "int",
                        "extraction_instructions": "the age",
                    }
                ],
                classification_extractions=[
                    {
                        "field_name": "intent",
                        "intents": [
                            {"name": "buy", "description": "buys"},
                            {"name": "browse", "description": "looks"},
                        ],
                        "fallback_intent": "browse",
                    }
                ],
            ),
        )
        found = _found(definition)
        assert ("State", "field_extractions", "a") in found
        assert ("State", "classification_extractions", "a") in found

    def test_the_walk_reaches_models_nested_below_a_current_field(self, monkeypatch):
        # No shipped nested field is newer than its container, so pretend one is.
        monkeypatch.setitem(FIELD_VERSIONS, "IntentDefinition.description", "4.2")
        definition = _definition(
            "4.1",
            a=_state(
                "a",
                classification_extractions=[
                    {
                        "field_name": "intent",
                        "intents": [
                            {"name": "buy", "description": "buys"},
                            {"name": "browse", "description": "looks"},
                        ],
                        "fallback_intent": "browse",
                    }
                ],
            ),
        )
        assert _found(definition) == {("IntentDefinition", "description", "a")}

    def test_the_result_is_deterministic_and_a_tuple(self):
        definition = _definition(
            "4.1", b=_synthesize_state("b"), a=_synthesize_state("a")
        )
        first = newer_fields(definition)
        assert isinstance(first, tuple)
        assert first == newer_fields(definition)
        assert [f.state_id for f in first] == ["b", "a"]

    def test_the_definition_is_not_mutated(self):
        definition = _definition("4.1", solve=_synthesize_state())
        before = definition.model_dump()
        newer_fields(definition)
        assert definition.model_dump() == before


class TestDefaultVersion:
    def test_an_omitted_version_loads_as_the_default(self):
        definition = FSMDefinition(
            name="d",
            description="d",
            initial_state="a",
            states={
                "a": {"id": "a", "description": "a", "purpose": "a"},
            },
        )
        assert definition.version == SCHEMA_VERSION_DEFAULT


def _declared_body(version: str | None, *, with_synthesize: bool) -> dict[str, Any]:
    """A raw definition dict (what a file holds); `version=None` omits the key."""
    solve = _synthesize_state() if with_synthesize else _state("solve")
    body: dict[str, Any] = {
        "name": "Registry",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": _state(
                "start",
                transitions=[
                    {"target_state": "solve", "description": "go", "priority": 1},
                    {"target_state": "end", "description": "skip", "priority": 2},
                ],
            ),
            "solve": solve,
            "end": {"id": "end", "description": "d", "purpose": "p"},
        },
    }
    if version is not None:
        body["version"] = version
    return body


@contextlib.contextmanager
def _captured_warnings() -> typing.Iterator[list[str]]:
    """Library logging on, a sink collecting every WARNING line; restored on exit."""
    from fsm_llm.logging import logger

    lines: list[str] = []
    logger.enable("fsm_llm")
    sink_id = logger.add(lambda m: lines.append(str(m)), level="WARNING")
    try:
        yield lines
    finally:
        logger.remove(sink_id)
        logger.disable("fsm_llm")


def _loader_warnings(body: dict[str, Any]) -> list[str]:
    """Build the definition with library logging on; return its WARNING lines."""
    with _captured_warnings() as lines:
        FSMDefinition(**body)
    return lines


class TestLoaderWarning:
    """The loader names a field newer than the declared version, once, never raising."""

    def test_a_declared_older_version_logs_one_warning_naming_the_field(self):
        lines = _loader_warnings(_declared_body("4.1", with_synthesize=True))
        assert len(lines) == 1
        assert "State.synthesize" in lines[0]
        assert "'solve'" in lines[0]
        assert "4.1" in lines[0]
        assert "4.2" in lines[0]

    def test_the_definition_still_loads(self):
        body = _declared_body("4.1", with_synthesize=True)
        definition = FSMDefinition(**body)
        assert definition.version == "4.1"
        assert "synthesize" in definition.states["solve"].model_fields_set

    def test_no_warning_when_nothing_is_newer_or_the_version_is_unchecked(
        self, subtests
    ):
        for version in ["4.2", None, "3.0", "v4.1", "4", "4.1.1", "9.0"]:
            with subtests.test(version=version):
                assert (
                    _loader_warnings(_declared_body(version, with_synthesize=True))
                    == []
                )

    def test_no_warning_for_a_definition_that_uses_no_newer_field(self):
        assert _loader_warnings(_declared_body("4.1", with_synthesize=False)) == []

    def test_one_warning_lists_every_finding(self):
        body = _declared_body("4.1", with_synthesize=True)
        other = _synthesize_state("other")
        body["states"]["other"] = other
        body["states"]["start"]["transitions"].append(
            {"target_state": "other", "description": "go", "priority": 3}
        )
        lines = _loader_warnings(body)
        assert len(lines) == 1
        assert "'solve'" in lines[0] and "'other'" in lines[0]


class TestLoaderWarnsOncePerDefinitionObject:
    """D-003: a definition object reports its findings once, not once per frame.

    pydantic runs the after-validator of `FSMDefinition` again whenever an
    instance is validated as a field of another model (`FSMStackFrame` in
    `API.start_conversation` and `push_fsm`), so without a per-object flag a
    server with library logging on logged one WARNING per conversation.
    """

    @staticmethod
    def _body() -> dict[str, Any]:
        body = _declared_body("4.0", with_synthesize=False)
        body["states"]["solve"]["extraction_instructions"] = "pull a name"
        return body

    @staticmethod
    def _version_lines(lines: list[str]) -> list[str]:
        return [line for line in lines if "needs definition version" in line]

    def test_one_warning_over_construct_start_converse_and_push(self):
        from fsm_llm import API
        from fsm_llm.testing import MockLLM2Interface

        with _captured_warnings() as lines:
            definition = FSMDefinition(**self._body())
            assert len(self._version_lines(lines)) == 1

            api = API.from_definition(definition, llm_interface=MockLLM2Interface())
            first, _ = api.start_conversation()
            second, _ = api.start_conversation()
            api.converse("hello", first)
            api.converse("hello again", second)
            assert len(self._version_lines(lines)) == 1

            # a pushed definition object was already reported at its construction
            api.push_fsm(first, definition)
            assert len(self._version_lines(lines)) == 1

    def test_a_pushed_dict_is_a_new_definition_and_warns_once(self):
        from fsm_llm import API
        from fsm_llm.testing import MockLLM2Interface

        api = API.from_definition(_definition("4.2"), llm_interface=MockLLM2Interface())
        conversation_id, _ = api.start_conversation()
        with _captured_warnings() as lines:
            api.push_fsm(conversation_id, self._body())
        assert len(self._version_lines(lines)) == 1

    def test_a_second_independent_definition_warns_again(self):
        with _captured_warnings() as lines:
            FSMDefinition(**self._body())
            FSMDefinition(**self._body())
        assert len(self._version_lines(lines)) == 2

    def test_a_collected_definition_leaves_no_entry_behind(self):
        import gc

        from fsm_llm.core.definitions import fsm as definitions

        definition = FSMDefinition(**self._body())
        key = id(definition)
        assert key in definitions._REPORTED_DEFINITIONS
        del definition
        gc.collect()
        assert key not in definitions._REPORTED_DEFINITIONS

    def test_the_flag_changes_neither_dump_nor_equality_nor_id(self):
        from fsm_llm.engine.api.conversation import API

        reported = FSMDefinition(**self._body())
        fresh = FSMDefinition(**self._body())
        assert reported == fresh
        assert reported.model_dump() == fresh.model_dump()
        assert not any(key.startswith("_") for key in reported.model_dump())
        assert (
            API.process_fsm_definition(reported)[1]
            == (API.process_fsm_definition(self._body())[1])
        )


class TestValidatorWarning:
    """`FSMValidator` carries the same fact as a WARNING and never an error."""

    def test_the_report_warns_about_the_newer_field(self):
        from fsm_llm.core.verify import FSMValidator

        result = FSMValidator(_declared_body("4.1", with_synthesize=True)).validate()
        hits = [w for w in result.warnings if "State.synthesize" in w]
        assert len(hits) == 1
        assert "'solve'" in hits[0] and "4.1" in hits[0] and "4.2" in hits[0]
        assert not any("State.synthesize" in e for e in result.errors)

    def test_the_verdict_is_what_it_was_without_the_warning(self):
        from fsm_llm.core.verify import FSMValidator

        older = FSMValidator(_declared_body("4.1", with_synthesize=True)).validate()
        current = FSMValidator(_declared_body("4.2", with_synthesize=True)).validate()
        assert older.is_valid is current.is_valid is True
        assert older.errors == current.errors
        assert not any("needs definition version" in w for w in current.warnings)

    def test_no_warning_in_the_report_when_nothing_is_newer(self, subtests):
        for version in ["4.2", None, "3.0", "v4.1", "4", "9.0"]:
            with subtests.test(version=version):
                from fsm_llm.core.verify import FSMValidator

                result = FSMValidator(
                    _declared_body(version, with_synthesize=True)
                ).validate()
                assert not any("needs definition version" in w for w in result.warnings)

    def test_never_stricter_than_the_loader(self, subtests):
        for version in ["3.0", "4.0", "4.1", "4.2", "v4.1", "4.1.1", "9.0"]:
            for with_synthesize in [True, False]:
                with subtests.test(version=version, with_synthesize=with_synthesize):
                    from pydantic import ValidationError

                    from fsm_llm.core.verify import FSMValidator

                    body = _declared_body(version, with_synthesize=with_synthesize)
                    try:
                        FSMDefinition(**body)
                        loads = True
                    except ValidationError:
                        loads = False
                    assert FSMValidator(body).validate().is_valid is loads

    def test_a_definition_the_loader_refuses_gets_no_version_warning(self):
        from fsm_llm.core.verify import FSMValidator

        body = _declared_body("4.1", with_synthesize=True)
        body["initial_state"] = "nowhere"
        result = FSMValidator(body).validate()
        assert result.is_valid is False
        assert not any("needs definition version" in w for w in result.warnings)


def _example_definition_bodies() -> list[tuple[str, dict[str, Any]]]:
    from pathlib import Path

    root = Path(__file__).parent.parent.parent / "examples"
    found = []
    for path in sorted(root.glob("**/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and {"initial_state", "states"} <= data.keys():
            found.append((str(path.relative_to(root)), data))
    return found


def _agent_definition_bodies() -> list[tuple[str, dict[str, Any]]]:
    from fsm_llm.agents import fsm_definitions as fd
    from fsm_llm.tools import ToolRegistry
    from tests import pattern_fsms as pf

    registry = ToolRegistry()
    registry.register_function(lambda: "ok", name="search", description="Search")
    schemas = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Run lookup",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    return [
        ("orchestrator", pf.build_orchestrator_fsm()),
        ("adapt", pf.build_adapt_fsm()),
        ("reflexion", pf.build_reflexion_fsm(registry)),
        ("plan_execute", pf.build_plan_execute_fsm(registry)),
        ("react", pf.build_react_fsm(registry)),
        ("react_approval", pf.build_react_fsm(registry, include_approval_state=True)),
        ("self_consistency", pf.build_self_consistency_fsm()),
        ("debate", pf.build_debate_fsm()),
        ("rewoo", pf.build_rewoo_fsm(registry)),
        ("evalopt", pf.build_evalopt_fsm()),
        ("maker_checker", pf.build_maker_checker_fsm("make it", "check it")),
        ("meta_builder", fd.build_meta_builder_fsm()),
        ("native_fc", fd.build_native_fc_fsm(schemas, instructions="Use the tools.")),
    ]


class TestShippedDefinitionsUseNoNewerField:
    """Read-only sweep: the baseline tiers are right when no shipped file is flagged."""

    def test_the_sweeps_find_something_to_check(self):
        assert len(_example_definition_bodies()) >= 10
        assert len(_agent_definition_bodies()) >= 10

    def test_no_example_declares_a_version_older_than_its_fields(self):
        flagged = {}
        for label, body in _example_definition_bodies():
            findings = newer_fields(FSMDefinition(**body))
            if findings:
                flagged[label] = [f.message for f in findings]
        assert not flagged

    def test_no_agent_built_definition_uses_a_field_newer_than_4_1(self):
        # The builders omit `version`, so they would take the default and could
        # never be flagged; declare 4.1 so the check bites.
        flagged = {}
        for label, body in _agent_definition_bodies():
            # `State.llm` is the 5.0 name of the 4.1 field `completion` (plan 31d45e86 D-021):
            # a builder that wears it is not using a newer FIELD, only its new name.
            # The `react`, `reflexion`, `maker_checker`, `evalopt`, `debate`, `rewoo`, `plan_execute`, `orchestrator`, `adapt` and `self_consistency` builders instantiate a graph template (plans
            # b6b24aef and 791517ca), a 5.0 document by design (the `call` state and the arrival fields `set` and
            # `clear` are what makes it a graph of pure states); it never declares 4.1, so those fields
            # are expected. `native_fc` is a graph too (plan 86494fb1), though no template.
            findings = [
                f
                for f in newer_fields(FSMDefinition(**{**body, "version": "4.1"}))
                if (f.model, f.field) != ("State", "llm")
                and not (
                    label
                    in {
                        "adapt",
                        "native_fc",
                        "orchestrator",
                        "react",
                        "react_approval",
                        "reflexion",
                        "maker_checker",
                        "evalopt",
                        "debate",
                        "rewoo",
                        "plan_execute",
                        "self_consistency",
                    }
                    and f.field
                    in {"call", "set", "clear", "say", "origin", "result", "parallel"}
                )
            ]
            if findings:
                flagged[label] = [f.message for f in findings]
        assert not flagged


# --------------------------------------------------------------
# fsm-llm-validate --upgrade (plan 9013b0e3 D-012, D-016)
# --------------------------------------------------------------


def _write_definition(path, version: Any = "4.1", **extra: Any):
    """Write a definition file; `version=None` omits the key. Returns the dict."""
    body = _declared_body(None, with_synthesize=False)
    if version is not None:
        body["version"] = version
    body.update(extra)
    path.write_text(json.dumps(body), encoding="utf-8")
    return body


def _without_version(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if k != "version"}


class TestUpgradeFsmFile:
    """`upgrade_fsm_file` validates first and stamps a file of any version from 4.0 up to below the default (4.0, 4.1, 4.2 and 4.3 today)."""

    @pytest.mark.parametrize("version", ["4.0", "4.1", "4.2", "4.3"])
    def test_an_older_version_is_rewritten_and_loads_clean(self, tmp_path, version):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        original = _write_definition(path, version)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is True and result.refusal is None
        after = json.loads(path.read_text(encoding="utf-8"))
        assert after["version"] == SCHEMA_VERSION_DEFAULT
        assert _without_version(after) == _without_version(original)
        assert list(after) == list(original)  # key order kept
        assert _loader_warnings(after) == []
        assert FSMDefinition(**after).version == SCHEMA_VERSION_DEFAULT

    @pytest.mark.parametrize(
        "version", ["1.3.0", "2.3", "3.0", "3.1.0", "3.9", "v4.1", "4.1.0", "", "x"]
    )
    def test_a_valid_fsm_with_a_foreign_or_pre_4_0_version_is_left_alone(
        self, tmp_path, version
    ):
        # The version may be the author's own revision string (D-016).
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, version)
        before = path.read_bytes()
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False
        assert result.refusal is not None and repr(version) in result.refusal
        assert path.read_bytes() == before

    @pytest.mark.parametrize(
        "text",
        [
            b'{"name": "my-app", "version": "1.3.0", "scripts": {"test": "x"}}',
            b'{"name": "my-app", "version": "4.1"}',
            b'{"version": "4.0"}',
            b'{"version": "4.1", "states": []}',
        ],
    )
    def test_a_json_object_that_is_not_an_fsm_is_left_byte_identical(
        self, tmp_path, text
    ):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "package.json"
        path.write_bytes(text)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False
        assert result.refusal is not None and "FSM definition" in result.refusal
        assert path.read_bytes() == text

    @pytest.mark.parametrize(
        "text",
        [
            b'{"name": "a", "name": "b", "version": "4.1"}',
            b'{"version": "4.1", "x": {"k": 1, "k": 2}}',
        ],
    )
    def test_duplicate_keys_are_refused_not_silently_dropped(self, tmp_path, text):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        path.write_bytes(text)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False
        assert result.refusal is not None and "duplicate" in result.refusal
        assert path.read_bytes() == text

    def test_a_valid_file_with_a_duplicate_key_is_refused(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        text = path.read_text(encoding="utf-8")
        path.write_text(
            text.replace('"name"', '"name": "z", "name"', 1), encoding="utf-8"
        )
        before = path.read_bytes()
        assert "duplicate" in (upgrade_fsm_file(str(path)).refusal or "")
        assert path.read_bytes() == before

    def test_rewriting_normalises_line_endings_and_numbers(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        body = _write_definition(path, "4.1")
        body["extra_number"] = 1
        crlf = json.dumps(body, indent=4).replace("\n", "\r\n")
        crlf = crlf.replace('"extra_number": 1', '"extra_number": 1e2')
        path.write_bytes(crlf.encode("utf-8"))
        assert upgrade_fsm_file(str(path)).rewritten is True
        raw = path.read_bytes()
        assert b"\r" not in raw and b'"extra_number": 100.0' in raw

    @pytest.mark.parametrize("version", [SCHEMA_VERSION_DEFAULT, "9.0", "5.10"])
    def test_a_current_or_newer_version_is_never_touched(self, tmp_path, version):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, version)
        before = path.read_bytes()
        result = upgrade_fsm_file(str(path))
        # Nothing to do is not a failure: no refusal, so `main` keeps the
        # validation exit code.
        assert result.rewritten is False and result.refusal is None
        assert path.read_bytes() == before

    def test_an_omitted_version_is_left_omitted(self, tmp_path):
        # D-017: a missing `version` already means the default, so it is
        # "nothing to do" (no write, no refusal), like a current version.
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, None)
        before = path.read_bytes()
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and result.refusal is None
        assert path.read_bytes() == before

    def test_a_deeply_nested_file_is_a_refusal_not_a_crash(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "deep.json"
        text = ("[" * 100_000 + "]" * 100_000).encode()
        path.write_bytes(text)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and result.refusal is not None
        assert path.read_bytes() == text

    def test_a_deeply_nested_value_in_an_fsm_is_a_refusal_not_a_crash(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "deep.json"
        body = json.dumps(_declared_body("4.1", with_synthesize=False))[:-1]
        text = (body + ', "deep": ' + "[" * 100_000 + "]" * 100_000 + "}").encode()
        path.write_bytes(text)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and result.refusal is not None
        assert path.read_bytes() == text

    @pytest.mark.parametrize("depth", [500, 1_000, 2_000])
    def test_a_deep_extra_key_is_refused_on_every_interpreter(self, tmp_path, depth):
        # The 100,000-deep tests above are refused by the parser on a build with a
        # count-based recursion limit and reach the rewrite on a stack-based one
        # (3.14 and later), where the indent=2 dump of such a value needs gigabytes
        # (MemoryError). These depths parse on most builds, so they fail on the
        # parent: 3.11 to 3.15 rewrite 500 levels, and 3.12 raises RecursionError
        # out of the dump for 1,000 and 2,000 (3.11 refuses those at the parser).
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "deep.json"
        body = json.dumps(_declared_body("4.1", with_synthesize=False))[:-1]
        text = (body + ', "deep": ' + "[" * depth + "]" * depth + "}").encode()
        path.write_bytes(text)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and result.refusal is not None
        assert path.read_bytes() == text

    def test_a_deep_extra_key_the_parser_accepts_is_refused_for_its_nesting(
        self, tmp_path
    ):
        # 500 levels parse on every build, so the refusal comes from the guard.
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "deep.json"
        body = json.dumps(_declared_body("4.1", with_synthesize=False))[:-1]
        text = (body + ', "deep": ' + "[" * 500 + "]" * 500 + "}").encode()
        path.write_bytes(text)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and "nested" in (result.refusal or "")
        assert path.read_bytes() == text

    @staticmethod
    def _definition_nested_to(tmp_path, total_depth: int):
        """A 4.1 file whose deepest container sits at `total_depth` (root is 1)."""
        path = tmp_path / "edge.json"
        body = json.dumps(_declared_body("4.1", with_synthesize=False))[:-1]
        extra = total_depth - 1  # the root object is level 1, the value starts at 2
        text = (body + ', "deep": ' + "[" * extra + "]" * extra + "}").encode()
        path.write_bytes(text)
        return path, text

    def test_exactly_the_nesting_cap_is_rewritten_and_one_more_is_refused(
        self, tmp_path
    ):
        from fsm_llm.core.verify import upgrade_fsm_file
        from fsm_llm.core.verify.upgrade import _MAX_NESTING_DEPTH

        path, text = self._definition_nested_to(tmp_path, _MAX_NESTING_DEPTH)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is True and result.refusal is None
        assert (
            json.loads(path.read_text(encoding="utf-8"))["version"]
            == SCHEMA_VERSION_DEFAULT
        )

        path, text = self._definition_nested_to(tmp_path, _MAX_NESTING_DEPTH + 1)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and "nested" in (result.refusal or "")
        assert path.read_bytes() == text

    def test_a_definition_at_the_maximum_jsonlogic_depth_still_upgrades(self, tmp_path):
        # The deepest OPERATOR nesting the loader accepts: a condition nested to
        # MAX_JSONLOGIC_DEPTH with a list argument per level (two containers a
        # level). Its container depth must leave at least 2x headroom under the
        # cap, so no realistic definition is refused for depth. The loader does not
        # bound data values (a list nested in an `in` argument), so a loadable file
        # deeper than the cap is refused, not rewritten.
        from fsm_llm.constants import MAX_JSONLOGIC_DEPTH
        from fsm_llm.core.verify import upgrade_fsm_file
        from fsm_llm.core.verify.upgrade import _MAX_NESTING_DEPTH

        logic: Any = {"var": "x"}
        for _ in range(MAX_JSONLOGIC_DEPTH):
            logic = {"and": [logic, True]}
        body = _declared_body("4.1", with_synthesize=False)
        body["states"]["start"]["transitions"][0]["conditions"] = [
            {"description": "c", "logic": logic}
        ]
        path = tmp_path / "logic.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        deepest, stack = 0, [(body, 1)]
        while stack:
            node, level = stack.pop()
            children = (
                node.values()
                if isinstance(node, dict)
                else node
                if isinstance(node, list)
                else ()
            )
            if isinstance(node, dict | list):
                deepest = max(deepest, level)
            stack.extend((child, level + 1) for child in children)
        assert deepest * 2 <= _MAX_NESTING_DEPTH
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is True and result.refusal is None

    def test_a_loadable_definition_deeper_than_the_cap_is_refused_not_rewritten(
        self, tmp_path
    ):
        # The loader does not walk the data list of an `in` condition, so it accepts
        # a definition the guard refuses (the comment above `_MAX_NESTING_DEPTH`).
        from fsm_llm.core.definitions import FSMDefinition
        from fsm_llm.core.verify import upgrade_fsm_file
        from fsm_llm.core.verify.upgrade import _MAX_NESTING_DEPTH

        data: Any = 0
        for _ in range(_MAX_NESTING_DEPTH + 44):  # a container depth near 309
            data = [data]
        body = _declared_body("4.1", with_synthesize=False)
        body["states"]["start"]["transitions"][0]["conditions"] = [
            {"description": "c", "logic": {"in": [{"var": "x"}, data]}}
        ]
        FSMDefinition(**body)  # loads
        path = tmp_path / "data.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        before = path.read_bytes()

        result = upgrade_fsm_file(str(path))

        assert result.rewritten is False and "nested" in (result.refusal or "")
        assert path.read_bytes() == before

    @pytest.mark.parametrize("version", [4.1, 4, None, ["4.1"]])
    def test_a_non_string_version_is_left_alone(self, tmp_path, version):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        body = _declared_body(None, with_synthesize=False)
        body["version"] = version
        path.write_text(json.dumps(body), encoding="utf-8")
        before = path.read_bytes()
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and result.refusal is not None
        assert path.read_bytes() == before

    def test_the_second_run_writes_nothing(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.0")
        assert upgrade_fsm_file(str(path)).rewritten is True
        stamp = path.stat().st_mtime_ns
        data = path.read_bytes()
        os.utime(path, ns=(stamp - 10**10, stamp - 10**10))
        old = path.stat().st_mtime_ns
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and result.refusal is None
        assert path.read_bytes() == data
        assert path.stat().st_mtime_ns == old

    def test_the_text_is_indent_two_with_a_trailing_newline(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        upgrade_fsm_file(str(path))
        text = path.read_text(encoding="utf-8")
        assert text.endswith("}\n") and not text.endswith("\n\n")
        assert text == json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n"

    def test_non_ascii_text_is_kept_as_is(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1", persona="Zoë, 北京 — ok")
        upgrade_fsm_file(str(path))
        text = path.read_text(encoding="utf-8")
        assert "Zoë, 北京 — ok" in text
        assert "\\u" not in text

    @posix_only("file mode bits 0o644 and 0o600 are not kept by Windows")
    def test_the_file_mode_is_kept(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        path.chmod(0o644)
        upgrade_fsm_file(str(path))
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
        path.chmod(0o600)
        _write_definition(path, "4.0")
        path.chmod(0o600)
        upgrade_fsm_file(str(path))
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    def test_a_symlink_keeps_its_link_and_the_target_is_rewritten(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        real_dir = tmp_path / "real"
        real_dir.mkdir()
        target = real_dir / "fsm.json"
        _write_definition(target, "4.1")
        link = tmp_path / "link.json"
        symlink_or_skip(link, target)
        assert upgrade_fsm_file(str(link)).rewritten is True
        assert link.is_symlink()
        assert (
            json.loads(target.read_text(encoding="utf-8"))["version"]
            == SCHEMA_VERSION_DEFAULT
        )
        assert sorted(p.name for p in tmp_path.iterdir()) == ["link.json", "real"]

    def test_invalid_json_is_left_byte_identical(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        path.write_bytes(b'{"version": "4.1", ')
        assert upgrade_fsm_file(str(path)).refusal is not None
        assert path.read_bytes() == b'{"version": "4.1", '

    def test_a_non_object_json_is_left_byte_identical(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        path.write_bytes(b'["4.1"]')
        assert upgrade_fsm_file(str(path)).refusal is not None
        assert path.read_bytes() == b'["4.1"]'

    def test_a_missing_file_and_non_utf8_do_not_raise(self, tmp_path):
        from fsm_llm.core.verify import upgrade_fsm_file

        assert upgrade_fsm_file(str(tmp_path / "nope.json")).refusal is not None
        bad = tmp_path / "bad.json"
        bad.write_bytes(b"\xff\xfe\x00")
        assert upgrade_fsm_file(str(bad)).refusal is not None
        assert bad.read_bytes() == b"\xff\xfe\x00"

    @posix_only("a 0o555 directory refuses writes only under POSIX permission bits")
    def test_a_read_only_directory_leaves_the_file_untouched(self, tmp_path):
        skip_if_root()
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        before = path.read_bytes()
        tmp_path.chmod(0o555)
        try:
            result = upgrade_fsm_file(str(path))
            assert result.rewritten is False and result.refusal is not None
        finally:
            tmp_path.chmod(0o755)
        assert path.read_bytes() == before
        assert [p.name for p in tmp_path.iterdir()] == ["fsm.json"]

    def test_a_failed_replace_leaves_the_original_and_no_temp_file(
        self, tmp_path, monkeypatch
    ):
        from fsm_llm.core.verify import upgrade_fsm_file

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        before = path.read_bytes()

        def boom(src, dst):
            raise OSError("disk on fire")

        monkeypatch.setattr(os, "replace", boom)
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and "disk on fire" in (result.refusal or "")
        assert path.read_bytes() == before
        assert [p.name for p in tmp_path.iterdir()] == ["fsm.json"]


class TestValidateMainUpgrade:
    """`main(path, upgrade=True)` and `--upgrade` validate, report that result, then rewrite."""

    @pytest.fixture(autouse=True)
    def _keep_logging_state(self, monkeypatch):
        # `main` re-enables library logging and `main_cli` installs a stderr
        # handler (process-global loguru state). A handler bound to pytest's
        # capture stream would break every later test that prints a record, so
        # stub the handler setup and restore the library's disabled default.
        import fsm_llm.core.verify.cli as validator_module
        from fsm_llm.logging import logger

        monkeypatch.setattr(validator_module, "setup_cli_logging", lambda level: 0)
        yield
        logger.disable("fsm_llm")

    def test_main_rewrites_then_validates_and_stdout_is_the_report(
        self, tmp_path, capsys
    ):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        assert main(str(path), upgrade=True) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["is_valid"] is True
        assert (
            json.loads(path.read_text(encoding="utf-8"))["version"]
            == SCHEMA_VERSION_DEFAULT
        )

    def test_the_report_is_the_pre_upgrade_one_and_a_second_run_sees_the_upgrade(
        self, tmp_path, capsys
    ):
        # plan 8525c797 step 10: validate first, so the version warnings of the
        # file as handed in stay in the report; the rewrite shows on the next run.
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        body = _declared_body("4.1", with_synthesize=True)
        path.write_text(json.dumps(body), encoding="utf-8")
        assert main(str(path), upgrade=False) == 0
        before = json.loads(capsys.readouterr().out)
        assert any("needs definition version" in w for w in before["warnings"])
        assert main(str(path), upgrade=True) == 0
        during = json.loads(capsys.readouterr().out)
        assert during == before
        assert (
            json.loads(path.read_text(encoding="utf-8"))["version"]
            == SCHEMA_VERSION_DEFAULT
        )
        assert main(str(path), upgrade=False) == 0
        after = json.loads(capsys.readouterr().out)
        assert not any("needs definition version" in w for w in after["warnings"])

    def test_a_4_0_file_with_a_call_state_keeps_its_version_finding_under_upgrade(
        self, tmp_path, capsys
    ):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        body = _declared_body("4.0", with_synthesize=False)
        body["states"]["work"] = _call_state()
        body["states"]["start"]["transitions"].append(
            {"target_state": "work", "description": "call", "priority": 3}
        )
        path.write_text(json.dumps(body), encoding="utf-8")
        assert main(str(path), upgrade=True) == 0  # upgraded: the validation's exit
        report = json.loads(capsys.readouterr().out)
        assert any(
            "State.call" in w and "needs definition version 4.3" in w
            for w in report["warnings"]
        )
        assert (
            json.loads(path.read_text(encoding="utf-8"))["version"]
            == SCHEMA_VERSION_DEFAULT
        )

    def test_an_invalid_file_is_reported_and_never_rewritten_under_upgrade(
        self, tmp_path, capsys
    ):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        body = _declared_body("4.1", with_synthesize=False)
        body["states"]["orphan"] = _state("orphan")  # an orphaned state: refused
        text = json.dumps(body)
        path.write_text(text, encoding="utf-8")
        assert main(str(path), upgrade=True) == 1
        assert json.loads(capsys.readouterr().out)["is_valid"] is False
        assert path.read_text(encoding="utf-8") == text

    def test_without_the_flag_nothing_is_written(self, tmp_path, capsys):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        before = path.read_bytes()
        assert main(str(path)) == 0
        json.loads(capsys.readouterr().out)
        assert path.read_bytes() == before

    @pytest.mark.parametrize("version", ["4.0", "4.1"])
    def test_a_4_0_or_4_1_fsm_is_upgraded_and_exits_zero(
        self, tmp_path, capsys, version
    ):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        original = _write_definition(path, version)
        assert main(str(path), upgrade=True) == 0
        json.loads(capsys.readouterr().out)
        after = json.loads(path.read_text(encoding="utf-8"))
        assert after["version"] == SCHEMA_VERSION_DEFAULT
        assert _without_version(after) == _without_version(original)

    @pytest.mark.parametrize("version", [SCHEMA_VERSION_DEFAULT, "5.10", "9.0", None])
    def test_a_current_newer_or_omitted_fsm_is_a_no_op_with_the_validation_exit(
        self, tmp_path, capsys, version
    ):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        _write_definition(path, version)
        before = path.read_bytes()
        stamp = path.stat().st_mtime_ns
        assert main(str(path), upgrade=True) == 0
        assert json.loads(capsys.readouterr().out)["is_valid"] is True
        assert path.read_bytes() == before
        assert path.stat().st_mtime_ns == stamp

    def test_a_deeply_nested_file_exits_one_with_no_traceback_and_a_report(
        self, tmp_path, capsys
    ):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "deep.json"
        text = ("[" * 100_000 + "]" * 100_000).encode()
        path.write_bytes(text)
        assert main(str(path)) == 1  # plain validation reports it as invalid
        assert json.loads(capsys.readouterr().out)["is_valid"] is False
        assert main(str(path), upgrade=True) == 1
        assert json.loads(capsys.readouterr().out)["is_valid"] is False
        assert path.read_bytes() == text

    def test_a_json_object_that_is_not_an_fsm_is_not_rewritten_and_exits_one(
        self, tmp_path, capsys
    ):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "package.json"
        text = b'{"name":"my-app","version":"1.3.0"}'
        path.write_bytes(text)
        assert main(str(path), upgrade=True) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["is_valid"] is False
        assert path.read_bytes() == text

    @pytest.mark.parametrize("version", ["1.3.0", "3.0", "v4.1"])
    def test_a_valid_fsm_with_a_foreign_version_exits_one_untouched(
        self, tmp_path, capsys, version
    ):
        # Validation passes, but the asked upgrade did not happen: exit 1.
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        _write_definition(path, version)
        before = path.read_bytes()
        assert main(str(path), upgrade=True) == 1
        assert json.loads(capsys.readouterr().out)["is_valid"] is True
        assert path.read_bytes() == before
        # Without the flag the same file is just validated.
        assert main(str(path)) == 0
        capsys.readouterr()

    def test_duplicate_keys_exit_one_untouched(self, tmp_path, capsys):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        text = b'{"name": "a", "name": "b", "version": "4.1"}'
        path.write_bytes(text)
        assert main(str(path), upgrade=True) == 1
        json.loads(capsys.readouterr().out)
        assert path.read_bytes() == text

    @posix_only("a 0o555 directory refuses writes only under POSIX permission bits")
    def test_a_failed_write_exits_one_and_stdout_is_still_the_report(
        self, tmp_path, capsys
    ):
        skip_if_root()
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        before = path.read_bytes()
        tmp_path.chmod(0o555)
        try:
            code = main(str(path), upgrade=True)
        finally:
            tmp_path.chmod(0o755)
        assert code == 1
        assert json.loads(capsys.readouterr().out)["is_valid"] is True
        assert path.read_bytes() == before

    def test_a_failed_replace_exits_one(self, tmp_path, capsys, monkeypatch):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.1")
        before = path.read_bytes()

        def boom(src, dst):
            raise OSError("disk on fire")

        monkeypatch.setattr(os, "replace", boom)
        assert main(str(path), upgrade=True) == 1
        json.loads(capsys.readouterr().out)
        assert path.read_bytes() == before

    @pytest.mark.parametrize("content", [b'{"version": "4.1", ', b"[1]"])
    def test_a_bad_file_is_reported_not_crashed_on(self, tmp_path, capsys, content):
        from fsm_llm.core.verify.cli import main

        path = tmp_path / "fsm.json"
        path.write_bytes(content)
        assert main(str(path), upgrade=True) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["is_valid"] is False
        assert path.read_bytes() == content

    def test_main_cli_honours_the_flag(self, tmp_path, capsys, monkeypatch):
        from fsm_llm.core.verify.cli import main_cli

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.0")
        monkeypatch.setattr(
            sys, "argv", ["fsm-llm-validate", "--fsm", str(path), "--upgrade"]
        )
        with pytest.raises(SystemExit) as exit_info:
            main_cli()
        assert exit_info.value.code == 0
        json.loads(capsys.readouterr().out)
        assert (
            json.loads(path.read_text(encoding="utf-8"))["version"]
            == SCHEMA_VERSION_DEFAULT
        )

    def test_main_cli_exits_one_for_a_refused_upgrade(
        self, tmp_path, capsys, monkeypatch
    ):
        from fsm_llm.core.verify.cli import main_cli

        path = tmp_path / "fsm.json"
        _write_definition(path, "1.3.0")
        before = path.read_bytes()
        monkeypatch.setattr(
            sys, "argv", ["fsm-llm-validate", "--fsm", str(path), "--upgrade"]
        )
        with pytest.raises(SystemExit) as exit_info:
            main_cli()
        assert exit_info.value.code == 1
        json.loads(capsys.readouterr().out)
        assert path.read_bytes() == before

    def test_main_cli_without_the_flag_writes_nothing(
        self, tmp_path, capsys, monkeypatch
    ):
        from fsm_llm.core.verify.cli import main_cli

        path = tmp_path / "fsm.json"
        _write_definition(path, "4.0")
        before = path.read_bytes()
        monkeypatch.setattr(sys, "argv", ["fsm-llm-validate", "--fsm", str(path)])
        with pytest.raises(SystemExit):
            main_cli()
        assert path.read_bytes() == before
