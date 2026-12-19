"""``check_executable``: ``load_executable`` as one ``CheckReport`` (plan 276ef57a iteration 2, step 13).

The verdict of the load sequence (V1 to V7) in the finding type
``check_fsm`` uses, so the repair loop of the meta-builder asks one helper for every artifact type:
``code`` is the tag of the load step, and ``repair_text`` is the same capped, defanged text.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.definitions.call_chain import ChainStep, call_chain
from fsm_llm.core.verify.check import CheckReport, check_executable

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
    def test_a_name_off_the_allow_list_is_a_model_error(self) -> None:
        report = check_executable(_graph(), allow={"executables": []})

        assert ("error", "model") in _codes(report)

    def test_a_document_the_models_refuse_is_a_schema_error(self) -> None:
        report = check_executable({"kind": "workflow"}, allow=_ALLOW)

        assert not report.is_valid
        assert {code for _, code in _codes(report)} == {"schema"}

    def test_an_unknown_origin_is_refused_loudly(self) -> None:
        with pytest.raises(ValueError, match="origin"):
            check_executable(_graph(), origin="robot")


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
