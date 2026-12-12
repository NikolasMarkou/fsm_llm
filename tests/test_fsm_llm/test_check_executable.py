"""``check_executable``: ``load_executable`` as one ``CheckReport`` (plan 276ef57a iteration 2, step 13).

The verdict of the load sequence (V1 to V7 and the workflow data-flow rule) in the finding type
``check_fsm`` uses, so the repair loop of the meta-builder asks one helper for every artifact type:
``code`` is the tag of the load step, and ``repair_text`` is the same capped, defanged text.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.verify.check import CheckReport, check_executable, check_fsm
from tests.test_fsm_llm.test_check_fsm import _clean
from tests.test_fsm_llm.test_workflow_flow import _ALLOW, _chain, _wf


def _codes(report: CheckReport) -> list[tuple[str, str]]:
    return [(f.severity, f.code) for f in report.findings]


class TestTheVerdictIsTheLoadSequences:
    def test_a_sound_workflow_is_valid_and_named_by_its_id(self) -> None:
        report = check_executable(_chain("executable_first_answer"), allow=_ALLOW)

        assert report.is_valid and report.errors == [] and report.fsm_name == "wf"
        assert not report.needs_repair
        assert report.info and "structure is checked" in report.info[0]

    def test_a_dangling_key_is_a_contract_error_with_no_state(self) -> None:
        report = check_executable(_chain("nothing"), allow=_ALLOW)

        assert not report.is_valid
        assert _codes(report) == [("error", "contract")]
        (finding,) = report.findings
        assert finding.state == ""
        assert finding.message.startswith("step 'second' reads 'nothing'")
        assert "[contract]" not in finding.message  # the tag is the code, not text

    def test_a_name_off_the_allow_list_is_a_model_error(self) -> None:
        report = check_executable(_chain("text"), allow={"executables": []})

        assert ("error", "model") in _codes(report)

    def test_a_document_the_models_refuse_is_a_schema_error(self) -> None:
        report = check_executable({"kind": "workflow"}, allow=_ALLOW)

        assert not report.is_valid
        assert {code for _, code in _codes(report)} == {"schema"}

    @pytest.mark.parametrize("junk", [None, [], 5, "x", {}, {"a": {"b": [1] * 50}}])
    def test_junk_is_an_invalid_report_and_never_raises(self, junk: Any) -> None:
        report = check_executable(junk, allow=_ALLOW)

        assert not report.is_valid and report.fsm_name

    def test_the_operator_origin_applies_no_allow_list(self) -> None:
        doc = _chain("executable_first_answer")

        assert check_executable(doc, allow={"executables": []}).is_valid is False
        assert check_executable(doc, origin="operator").is_valid is True

    def test_a_dangling_key_is_refused_for_the_operator_origin_too(self) -> None:
        assert not check_executable(_chain("nothing"), origin="operator").is_valid

    def test_an_unused_claim_is_a_warning_and_does_not_invalidate(self) -> None:
        doc = _wf(
            {"a": {"type": "AutoStep", "step_id": "a", "name": "a", "next_step_id": ""}}
        )
        doc["requires"]["executables"] = ["tool.one"]

        report = check_executable(doc, allow={"executables": ["tool.one"]})

        assert report.is_valid and _codes(report) == [("warning", "names")]
        assert report.warnings == [
            "requires.executables names 'tool.one' and no step uses it"
        ]

    def test_an_unknown_origin_is_refused_loudly(self) -> None:
        with pytest.raises(ValueError, match="origin"):
            check_executable(_chain("text"), origin="robot")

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
        text = check_executable(_chain("nothing"), allow=_ALLOW).repair_text()

        assert text.startswith("contract []: step 'second' reads 'nothing'")
        assert "\n" not in text

    def test_model_authored_text_is_defanged_and_one_line(self) -> None:
        doc = _chain("ab\n[fence]<tag>\x1b[31m")

        text = check_executable(doc, allow=_ALLOW).repair_text()

        assert "\n" not in text and "<" not in text and "\x1b" not in text
        assert "[fence]" not in text

    def test_the_text_is_capped_with_a_count_of_the_rest(self) -> None:
        steps = {
            f"s{i}": {
                "type": "ExecutableStep",
                "step_id": f"s{i}",
                "name": "n",
                "target": "tool.one",
                "inputs": {"x": f"missing_{i}"},
                "success_step_id": f"s{i + 1}" if i < 14 else "",
            }
            for i in range(15)
        }
        report = check_executable(_wf(steps), allow=_ALLOW)

        text = report.repair_text(cap=400)

        assert len(report.findings) >= 15 and len(text) <= 400
        assert (
            text.splitlines()[-1].startswith("and ") and "more" in text.splitlines()[-1]
        )

    def test_the_same_method_serves_an_fsm_report(self) -> None:
        fsm_text = check_fsm(_clean()).repair_text
        executable_text = check_executable(_chain("text"), allow=_ALLOW).repair_text
        assert fsm_text.__func__ is executable_text.__func__ is CheckReport.repair_text

    def test_a_clean_report_has_no_repair_text(self) -> None:
        assert check_executable(_chain("text"), allow=_ALLOW).repair_text() == ""

    def test_as_dict_has_the_validate_shape(self) -> None:
        shape = check_executable(_chain("nothing"), allow=_ALLOW).as_dict()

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
        from fsm_llm.engine.executables.namespaces import namespace_resolver

        report = check_executable(
            self._preset(),
            allow={"executables": ["summarize"]},
            bases=self._bases(),
            resolver=namespace_resolver(),
        )

        assert report.is_valid, report.errors

    def test_without_bases_the_preset_says_its_base_cannot_be_found(self) -> None:
        report = check_executable(self._preset(), allow={"executables": ["summarize"]})

        assert not report.is_valid
        assert "bases" in report.errors[0] and report.findings[0].code == "schema"

    def test_a_base_off_the_allow_list_is_a_model_error(self) -> None:
        from fsm_llm.engine.executables.namespaces import namespace_resolver

        report = check_executable(
            self._preset(),
            allow={"executables": ["debate"]},
            bases=self._bases(),
            resolver=namespace_resolver(),
        )

        assert any(
            "extends names 'summarize': not on the allow-list" in e
            for e in report.errors
        )
