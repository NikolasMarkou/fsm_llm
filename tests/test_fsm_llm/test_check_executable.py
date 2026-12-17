"""``check_executable``: ``load_executable`` as one ``CheckReport`` (plan 276ef57a iteration 2, step 13).

The verdict of the load sequence (V1 to V7) in the finding type
``check_fsm`` uses, so the repair loop of the meta-builder asks one helper for every artifact type:
``code`` is the tag of the load step, and ``repair_text`` is the same capped, defanged text.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.definitions.call_chain import ChainStep, call_chain
from fsm_llm.core.verify.check import CheckReport, check_executable, check_fsm
from tests.test_fsm_llm.test_check_fsm import _clean

_ALLOW = {"executables": ["tool.one", "tool.two"]}


def _graph(targets: tuple[str, ...] = ("tool.one", "tool.two")) -> dict[str, Any]:
    """A graph document that runs ``targets`` in a chain, the shape a workflow build writes."""
    steps = [
        ChainStep(f"s{i}", target, {"x": "text"}, {f"got_{i}": "answer"})
        for i, target in enumerate(targets)
    ]
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "wf",
        "name": "wf",
        "contract": {"inputs": ["text"], "outputs": ["got_0"]},
        "requires": {"tools": "none", "executables": sorted(set(targets))},
        "lifecycle": "draft",
        "body": {"fsm": {"name": "wf", "description": "d", **call_chain(steps)}},
    }


def _codes(report: CheckReport) -> list[tuple[str, str]]:
    return [(f.severity, f.code) for f in report.findings]


class TestTheVerdictIsTheLoadSequences:
    def test_a_sound_graph_is_valid_and_named_by_its_id(self) -> None:
        report = check_executable(_graph(), allow=_ALLOW)

        assert report.is_valid and report.errors == [] and report.fsm_name == "wf"

    def test_a_name_off_the_allow_list_is_a_model_error(self) -> None:
        report = check_executable(_graph(), allow={"executables": []})

        assert ("error", "model") in _codes(report)

    def test_a_document_the_models_refuse_is_a_schema_error(self) -> None:
        report = check_executable({"kind": "workflow"}, allow=_ALLOW)

        assert not report.is_valid
        assert {code for _, code in _codes(report)} == {"schema"}

    def test_the_removed_workflow_body_is_one_schema_line(self) -> None:
        doc = _graph()
        doc["body"] = {"initial_step_id": "one", "steps": {}}

        report = check_executable(doc, allow=_ALLOW)

        assert _codes(report) == [("error", "schema")]
        assert "fsm-llm-validate --fsm <file> --upgrade" in report.errors[0]

    @pytest.mark.parametrize("junk", [None, [], 5, "x", {}, {"a": {"b": [1] * 50}}])
    def test_junk_is_an_invalid_report_and_never_raises(self, junk: Any) -> None:
        report = check_executable(junk, allow=_ALLOW)

        assert not report.is_valid and report.fsm_name

    def test_the_operator_origin_applies_no_allow_list(self) -> None:
        doc = _graph()

        assert check_executable(doc, allow={"executables": []}).is_valid is False
        assert check_executable(doc, origin="operator").is_valid is True

    def test_an_unknown_origin_is_refused_loudly(self) -> None:
        with pytest.raises(ValueError, match="origin"):
            check_executable(_graph(), origin="robot")

    def test_an_fsm_envelope_is_checked_by_the_same_function(self) -> None:
        doc = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "bot",
            "contract": {"inputs": [], "outputs": []},
            "body": {"fsm": _clean()},
        }

        assert check_executable(doc, origin="operator").is_valid


class TestTheRepairTextIsTheFsmChecksOwn:
    def test_a_line_is_code_state_and_message(self) -> None:
        text = check_executable(_graph(), allow={"executables": []}).repair_text()

        assert text.startswith("model []: executables name 'tool.one'")

    def test_model_authored_text_is_defanged_and_one_line(self) -> None:
        doc = _graph(("tool.one",))
        doc["requires"]["tools"] = ["ab\n[fence]<tag>\x1b[31m"]

        text = check_executable(doc, allow=_ALLOW).repair_text()

        assert "\n" not in text and "<" not in text and "\x1b" not in text
        assert "[fence]" not in text

    def test_the_text_is_capped_with_a_count_of_the_rest(self) -> None:
        report = check_executable(
            _graph(tuple(f"tool.x{i}" for i in range(15))), allow=_ALLOW
        )

        text = report.repair_text(cap=400)

        assert len(report.findings) >= 15 and len(text) <= 400
        assert (
            text.splitlines()[-1].startswith("and ") and "more" in text.splitlines()[-1]
        )

    def test_the_same_method_serves_an_fsm_report(self) -> None:
        fsm_text = check_fsm(_clean()).repair_text
        executable_text = check_executable(_graph(), allow=_ALLOW).repair_text
        assert fsm_text.__func__ is executable_text.__func__ is CheckReport.repair_text

    def test_a_clean_report_has_no_repair_text(self) -> None:
        assert check_executable(_graph(), origin="operator").repair_text() == ""

    def test_as_dict_has_the_validate_shape(self) -> None:
        shape = check_executable(_graph(("tool.one",)), allow={}).as_dict()

        assert set(shape) == {"fsm_name", "is_valid", "errors", "warnings", "info"}
        assert shape["is_valid"] is False and len(shape["errors"]) == 1


class TestAPresetNeedsItsBases:
    @staticmethod
    def _preset() -> dict[str, Any]:
        return {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "helper",
            "name": "Helper",
            "description": "A named task over summarize",
            "contract": {
                "inputs": ["task"],
                "input_templates": {"task": "Summarize in two sentences:\n\n{{text}}"},
            },
            "body": {"extends": "summarize"},
        }

    @staticmethod
    def _bases() -> Any:
        import fsm_llm.agents  # noqa: F401  registers the built-in patterns
        from fsm_llm.engine.executables import ExecutableRegistry

        registry = ExecutableRegistry()
        registry.load_sources()

        def bases(ident: str) -> Any:
            try:
                return registry.get(ident).envelope
            except Exception:
                return None

        return bases

    def test_the_preset_loads_with_bases_and_a_resolver(self) -> None:

        report = check_executable(
            self._preset(),
            allow={"executables": ["summarize"]},
            bases=self._bases(),
        )

        assert report.is_valid, report.errors

    def test_without_bases_the_preset_says_its_base_cannot_be_found(self) -> None:
        report = check_executable(self._preset(), allow={"executables": ["summarize"]})

        assert not report.is_valid
        assert "bases" in report.errors[0] and report.findings[0].code == "schema"

    def test_a_base_off_the_allow_list_is_a_model_error(self) -> None:

        report = check_executable(
            self._preset(),
            allow={"executables": ["debate"]},
            bases=self._bases(),
        )

        assert any(
            "extends names 'summarize': not on the allow-list" in e
            for e in report.errors
        )


class TestSharedModelOriginPredicates:
    """The predicates V7 and synthesis gate G5 share (``core/verify/executable_model.py``)."""

    def test_a_name_can_be_reserved_and_secret_looking_at_once(self) -> None:
        from fsm_llm.core.verify.executable_model import refused_key_kinds

        assert refused_key_kinds("api_key") == [("secret-key", "looks like a secret")]
        assert refused_key_kinds("_x") == [("internal-key", "is internal")]
        assert refused_key_kinds("_x", internal_ok=True) == []
        assert refused_key_kinds("ok", reserved=frozenset({"ok"})) == [
            ("reserved-key", "is reserved")
        ]

    def test_the_codes_come_in_the_order_g5_reports_them(self) -> None:
        from fsm_llm.core.verify.executable_model import (
            document_refusals,
            setting_refusals,
            state_claim_refusals,
        )

        assert document_refusals(
            {"persona": "p", "template": {}, "roles": {"r": {}}}
        ) == [
            "persona-set",
            "template-set",
            "roles-set",
        ]
        assert document_refusals({"roles": {}}) == []
        assert state_claim_refusals({"origin": "o", "role": "r"}) == [
            "role-set",
            "origin-set",
        ]
        state = {
            "classification_extractions": [{"prompt_config": {}, "model": "m"}],
            "field_extractions": [{"validation_rules": {"pattern": "a"}}],
        }
        assert list(setting_refusals(state)) == [
            ("model-setting", "model"),
            ("model-setting", "prompt_config"),
            ("regex-pattern", ""),
        ]

    def test_a_tuple_valued_clear_is_read_as_a_list_by_both_gates(self) -> None:
        from fsm_llm.core.verify.key_positions import key_uses

        uses = key_uses({"clear": ("api_key", "_z")}, lambda position, expression: ())
        assert [use.name for use in uses] == ["api_key", "_z"]
