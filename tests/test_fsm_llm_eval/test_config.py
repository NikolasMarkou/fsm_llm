"""Tests for fsm_llm.eval.config: defaults, layering, validation, model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsm_llm.eval import (
    EvalConfigError,
    load_config,
    merge_config,
)


def _write_json(path: Path, obj) -> Path:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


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


class TestNoResolverOfItsOwn:
    """Plan ace7a8c8 D-048 (roadmap 0.15): ``llm.resolve_model`` is the only one."""


class TestLLMSettings:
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

    def test_non_utf8_config_file_is_a_config_error(self, tmp_path: Path):
        path = tmp_path / "c.json"
        path.write_bytes(b"\xff\xfe{")
        with pytest.raises(EvalConfigError, match=r"c\.json"):
            load_config(path)
