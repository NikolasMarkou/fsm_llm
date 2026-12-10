"""Tests for fsm_llm.eval.config: defaults, layering, validation, model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsm_llm.eval import (
    EvalConfig,
    EvalConfigError,
    load_config,
    merge_config,
)


def _write_json(path: Path, obj) -> Path:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


class TestDefaults:
    def test_every_field_has_a_default(self):
        config = EvalConfig()
        assert config.model is None
        assert config.workers == 4
        assert config.timeout == 120
        assert config.output_root == "evaluation"
        assert config.output_dir is None
        assert config.fail_under is None
        assert config.examples_dir == "examples"
        assert config.python is None
        assert config.example_timeouts == {}
        assert config.trials == 3
        assert config.temperature is None

    @pytest.mark.parametrize("layer", [{"trials": 0}, {"temperature": -0.1}])
    def test_case_settings_are_validated(self, layer):
        with pytest.raises(EvalConfigError):
            merge_config(layer)

    def test_merge_of_nothing_is_the_defaults(self):
        assert merge_config() == EvalConfig()
        assert merge_config(None, {}) == EvalConfig()


class TestLayering:
    def test_later_layers_win(self):
        config = merge_config({"workers": 2, "timeout": 9}, {"workers": 8})
        assert config.workers == 8
        assert config.timeout == 9

    def test_file_then_flags_precedence(self, tmp_path: Path):
        layer = load_config(
            _write_json(tmp_path / "c.json", {"workers": 2, "model": "a"})
        )
        config = merge_config(layer, {"model": "b"})
        assert (config.workers, config.model) == (2, "b")

    def test_tables_merge_key_by_key(self):
        config = merge_config(
            {"example_timeouts": {"a/x": 10, "a/y": 20}},
            {"example_timeouts": {"a/y": 30}},
        )
        assert config.example_timeouts == {"a/x": 10, "a/y": 30}


class TestValidation:
    def test_bad_layers_raise_config_error(self, subtests):
        for layer in [
            {"wrokers": 2},
            {"workers": 0},
            {"timeout": 0},
            {"fail_under": 101},
            {"fail_under": -1},
            {"example_timeouts": {"a/x": 0}},
            {"workers": "many"},
        ]:
            with subtests.test(layer=layer):
                with pytest.raises(EvalConfigError):
                    merge_config(layer)

    def test_load_rejects_unknown_key_naming_the_file(self, tmp_path: Path):
        path = _write_json(tmp_path / "bad.json", {"modle": "x"})
        with pytest.raises(EvalConfigError, match=r"bad\.json"):
            load_config(path)

    def test_load_rejects_non_object(self, tmp_path: Path):
        with pytest.raises(EvalConfigError, match="JSON object"):
            load_config(_write_json(tmp_path / "list.json", [1, 2]))

    def test_load_rejects_invalid_json(self, tmp_path: Path):
        path = tmp_path / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(EvalConfigError, match="not JSON"):
            load_config(path)

    def test_load_rejects_missing_file(self, tmp_path: Path):
        with pytest.raises(EvalConfigError, match="cannot read"):
            load_config(tmp_path / "missing.json")

    def test_load_returns_only_the_keys_set(self, tmp_path: Path):
        path = _write_json(tmp_path / "c.json", {"timeout": 60})
        assert load_config(path) == {"timeout": 60}


class TestNoResolverOfItsOwn:
    """Plan ace7a8c8 D-048 (roadmap 0.15): ``llm.resolve_model`` is the only one."""

    def test_the_package_exports_no_resolver(self):
        import fsm_llm.eval
        import fsm_llm.eval.config

        assert not hasattr(fsm_llm.eval, "resolve_model")
        assert "resolve_model" not in fsm_llm.eval.__all__
        assert not hasattr(fsm_llm.eval.config, "resolve_model")

    def test_a_config_model_is_just_a_value(self):
        assert EvalConfig().model is None
        assert EvalConfig(model="cfg-model").model == "cfg-model"


class TestLLMSettings:
    def test_defaults_leave_the_framework_in_charge(self):
        config = EvalConfig()
        assert config.temperature is None
        assert config.max_tokens is None
        assert config.llm_kwargs == {}

    def test_llm_kwargs_merge_key_by_key(self):
        config = merge_config(
            {"llm_kwargs": {"api_base": "http://a", "max_history_size": 3}},
            {"llm_kwargs": {"api_base": "http://b"}},
        )
        assert config.llm_kwargs == {"api_base": "http://b", "max_history_size": 3}

    def test_reserved_llm_kwargs_rejected(self, subtests):
        for key in [
            "model",
            "temperature",
            "max_tokens",
            "llm_interface",
            "path",
            "handlers",
            "transition_config",
            "session_store",
        ]:
            with subtests.test(key=key):
                with pytest.raises(EvalConfigError, match="llm_kwargs may not set"):
                    merge_config({"llm_kwargs": {key: 1}})

    def test_max_tokens_must_be_positive(self):
        with pytest.raises(EvalConfigError):
            merge_config({"max_tokens": 0})

    def test_non_utf8_config_file_is_a_config_error(self, tmp_path: Path):
        path = tmp_path / "c.json"
        path.write_bytes(b"\xff\xfe{")
        with pytest.raises(EvalConfigError, match=r"c\.json"):
            load_config(path)
