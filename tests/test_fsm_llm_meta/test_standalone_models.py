"""``MetaBuilderConfig`` and ``MetaBuilderResult`` are standalone models (plan f2de25c6 step 5.3, D-016).

They were subclasses of the agent config and result models (kept alive for the meta-builder alone; those models
are gone, plan f2de25c6 step 6). Each
silent-degradation path of the change has a row here, red on the parent commit (``ad7ce992``):

- a setting of an ``Agent`` that the meta-builder never reads is refused BY NAME, whatever its value
  (the parent accepted ``max_iterations`` and ``instructions``, and refused the other eight only when set
  off their default);
- ``create_agent("meta_builder", instructions=...)`` and the other settings of an ``Agent`` are a
  ``TypeError`` naming the keyword (the parent forwarded them to the provider);
- the settings object of another builder is no ``MetaBuilderConfig`` (the parent converted it, dropping what it did not read);
- ``MetaBuilderResult`` carries no trace, structured output, stop reason or reason of an agent run.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError

from fsm_llm.agents import MetaBuilderAgent, create_agent
from fsm_llm.agents.definitions import (
    ArtifactType,
    MetaBuilderConfig,
    MetaBuilderResult,
)
from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult

_UNREAD = (
    "max_iterations",
    "instructions",
    "enable_prompt_cache",
    "max_history_size",
    "transition_config",
    "output_schema",
    "reflect_every_n",
    "auto_summarize_after",
    "verification_fn",
    "force_final_tool",
)

_DEFAULT_OF = {
    "max_iterations": 10,
    "instructions": None,
    "enable_prompt_cache": False,
    "max_history_size": None,
    "transition_config": None,
    "output_schema": None,
    "reflect_every_n": None,
    "auto_summarize_after": None,
    "verification_fn": None,
    "force_final_tool": None,
}


class TestTheModelsAreStandalone:
    def test_neither_is_a_subclass_of_the_agent_models(self):
        assert not issubclass(MetaBuilderResult, RunResult)
        assert issubclass(MetaBuilderConfig, BaseModel)
        assert issubclass(MetaBuilderResult, BaseModel)

    def test_the_config_holds_exactly_the_settings_the_builder_reads(self):
        assert set(MetaBuilderConfig.model_fields) == {
            "model",
            "timeout_seconds",
            "temperature",
            "max_tokens",
            "max_turns",
            "max_repair_rounds",
            "max_repair_seconds",
        }

    def test_the_result_holds_the_build_and_nothing_of_an_agent_trace(self):
        assert set(MetaBuilderResult.model_fields) == {
            "answer",
            "status",
            "artifact_type",
            "artifact",
            "artifact_json",
            "is_valid",
            "validation_errors",
            "validation_warnings",
            "repair_rounds_used",
            "repair_seconds",
            "conversation_turns",
            "final_context",
        }


class TestRemovedSettingsAreRefusedByName:
    def test_an_unread_setting_is_refused_whatever_its_value(self, subtests):
        for name in _UNREAD:
            for at_default in [False, True]:
                with subtests.test(name=name, at_default=at_default):
                    value = _DEFAULT_OF[name] if at_default else _a_non_default(name)
                    with pytest.raises(ValidationError, match=name):
                        MetaBuilderConfig(model="m", **{name: value})

    def test_the_older_removed_build_fields_stay_refused(self, subtests):
        for name in [
            "build_temperature",
            "build_max_iterations",
            "build_timeout_seconds",
        ]:
            with subtests.test(name=name):
                with pytest.raises(ValidationError, match=name):
                    MetaBuilderConfig(model="m", **{name: 1})


def _a_non_default(name: str):
    return {
        "max_iterations": 20,
        "instructions": "be brief",
        "enable_prompt_cache": True,
        "max_history_size": 2,
        "transition_config": object(),
        "output_schema": BaseModel,
        "reflect_every_n": 3,
        "auto_summarize_after": 4,
        "verification_fn": lambda answer, context: True,
        "force_final_tool": "finish",
    }[name]


class TestTheSettingsItKeepsKeepTheirRules:
    """The rules of the four shared settings are the ones of an ``Agent`` (one function each)."""

    def test_a_bool_is_not_a_number(self, subtests):
        for name in ["temperature", "max_tokens", "timeout_seconds"]:
            with subtests.test(name=name):
                with pytest.raises(ValidationError, match="not a bool"):
                    MetaBuilderConfig(model="m", **{name: True})

    def test_a_bad_value_is_refused(self, subtests):
        for name, value, text in [
            ("temperature", 2.5, "between 0.0 and 2.0"),
            ("max_tokens", 0, "at least 1"),
            ("timeout_seconds", 0, "finite positive"),
            ("timeout_seconds", float("inf"), "finite positive"),
            ("timeout_seconds", float("nan"), "finite positive"),
            ("max_turns", 0, "at least 1"),
            ("model", "  ", "must not be blank"),
        ]:
            with subtests.test(name=name, value=value, text=text):
                kwargs = {"model": "m", name: value}
                with pytest.raises(ValidationError, match=text):
                    MetaBuilderConfig(**kwargs)

    def test_a_huge_int_limit_is_refused_and_its_message_is_short(self):
        with pytest.raises(ValidationError, match="at most") as info:
            MetaBuilderConfig(model="m", max_tokens=10**5000)
        assert len(str(info.value)) < 2000

    def test_the_model_default_is_the_environment_and_never_a_built_in(
        self, monkeypatch
    ):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        with pytest.raises(ValueError, match="LLM_MODEL"):
            MetaBuilderConfig()
        monkeypatch.setenv("LLM_MODEL", "provider/named")
        assert MetaBuilderConfig().model == "provider/named"


class TestTheAgentRefusesWhatItDoesNotRead:
    def test_create_agent_refuses_an_unread_setting_by_name(self, subtests):
        for name in _UNREAD:
            with subtests.test(name=name):
                with pytest.raises(TypeError, match=name):
                    create_agent("meta_builder", **{name: _a_non_default(name)})

    def test_create_agent_refuses_instructions_by_name(self):
        with pytest.raises(TypeError, match="instructions"):
            create_agent("meta_builder", instructions="Cite sources.")

    def test_a_setting_of_the_config_points_at_the_meta_builder_config(self, subtests):
        for name in ["model", "temperature", "max_tokens", "timeout_seconds"]:
            with subtests.test(name=name):
                with pytest.raises(TypeError) as info:
                    MetaBuilderAgent(**{name: 1})
                assert name in str(info.value)
                assert "MetaBuilderConfig" in str(info.value)
                assert "AgentConfig" not in str(
                    info.value
                )  # the name of the removed models is no longer spoken

    def test_a_settings_object_of_another_kind_is_refused_not_converted(self):
        # built once and passed by name: a step that rewrites inline ``config=...(...)`` calls
        # onto ``Agent`` keywords must leave this row alone (it would turn it into another test)
        plain = SimpleNamespace(model="x")
        with pytest.raises(TypeError, match="MetaBuilderConfig"):
            MetaBuilderAgent(config=plain)
        with pytest.raises(TypeError, match="MetaBuilderConfig"):
            create_agent("meta_builder", config=plain)

    def test_the_real_passthrough_names_still_reach_the_api(self):
        agent = MetaBuilderAgent(MetaBuilderConfig(model="m"), seed=3, caching=False)
        assert agent._api_kwargs == {"seed": 3, "caching": False}

    def test_a_meta_config_is_kept_as_it_is(self):
        config = MetaBuilderConfig(model="x", max_turns=3)
        assert MetaBuilderAgent(config).meta_config is config
        assert create_agent("meta_builder", config=config).meta_config is config

    def test_no_config_with_an_interface_takes_its_model_or_the_placeholder(
        self, monkeypatch
    ):
        monkeypatch.delenv("LLM_MODEL", raising=False)

        class _Llm:
            model = "provider/owned"

        assert (
            MetaBuilderAgent(llm_interface=_Llm()).meta_config.model == "provider/owned"
        )
        assert MetaBuilderAgent(llm_interface=object()).meta_config.model


class TestTheResult:
    def test_a_field_of_an_agent_result_is_refused(self, subtests):
        for name in ["trace", "structured_output", "stop_reason", "reason", "success"]:
            with subtests.test(name=name):
                # a value the old field accepted, so the refusal is the model's and not a type error
                value = {} if name == "trace" else None
                with pytest.raises(ValidationError, match=name):
                    MetaBuilderResult(**{name: value})

    def test_success_is_derived_from_the_status(self):
        assert MetaBuilderResult().success is True
        assert MetaBuilderResult(status=Status.FAILED).success is False

    def test_the_run_result_is_failed_for_an_invalid_artifact(self):
        result = MetaBuilderResult(
            artifact_type=ArtifactType.WORKFLOW,
            artifact={"name": "w"},
            is_valid=False,
            validation_errors=["bad"],
            answer="{}",
        )
        run = result.run_result()
        assert isinstance(run, RunResult)
        assert run.status is Status.FAILED
        assert run.outputs == {"artifact": {"name": "w"}, "artifact_type": "workflow"}
        assert run.answer == "{}"
        assert run.detail == {
            "stop_reason": None,
            "iterations_used": 0,
            "tools_used": [],
            "is_valid": False,
            "validation_errors": ["bad"],
        }

    def test_the_run_result_of_a_valid_build_keeps_the_status(self):
        assert MetaBuilderResult().run_result().status is Status.OK

    def test_str_is_the_answer(self):
        assert str(MetaBuilderResult(answer="the artifact")) == "the artifact"
