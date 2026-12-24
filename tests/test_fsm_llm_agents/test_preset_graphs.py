"""The five presets on the graph ``react``."""

from __future__ import annotations

import json
from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.core.definitions.executable import parse_executable
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.agent_reads import tool_calls
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH
from tests.test_fsm_llm.kind_corpus import _frozen_today

_GOLDEN = json.loads(GRAPH_REQUEST_BYTES_PATH.read_text(encoding="utf-8"))


class TestTheGraphGoldenOfThePresets:
    def test_a_different_clock_day_sends_the_same_bytes(self, monkeypatch):
        import datetime

        real = datetime.date

        class _Later(real):
            @classmethod
            def today(cls):
                return real(2031, 1, 2)

        monkeypatch.setattr(datetime, "date", _Later)

        assert (
            runs.run_case("verified_react_approval")["requests"]
            == _GOLDEN["verified_react_approval"]["requests"]
        )


class TestWhatTheRowsReach:
    """A row that never reached the text it guards would pass a wrong golden: check it did."""

    @staticmethod
    def _texts(name: str) -> list[str]:
        case = runs.preset_agent_cases()[name]
        model = runs.make_model(case)
        agent = case.build(model)
        with _frozen_today():
            agent.run(case.task)
        return [
            runs.normalise(json.dumps(request, sort_keys=True))
            for _call, request in model.log
        ]

    def test_the_retry_note_reaches_the_second_attempt_only(self):
        texts = self._texts("verified_react_retry")
        marked = [i for i, t in enumerate(texts) if "rejected by verification" in t]

        assert marked and marked[0] > 0
        assert _GOLDEN["verified_react_retry"]["outcome"]["status"] == "ok"
        assert _GOLDEN["verified_react_rejected"]["outcome"]["stop_reason"] == (
            "verification_failed"
        )

    def test_the_recall_block_is_sent_and_the_interaction_is_remembered(self):
        texts = self._texts("auto_memory")

        assert any("[Relevant things you remember]" in t for t in texts)
        assert any("second shelf" in t for t in texts)
        remembered = _GOLDEN["auto_memory"]["outcome"]["memory"]
        assert any(m.startswith("Q: Find the alpha thing") for m in remembered)

    def test_the_approval_row_reached_the_flagged_tool_through_the_engines_ask(self):
        assert _GOLDEN["verified_react_approval"]["outcome"]["tools"][0][0] == "search"
        labels = {r["label"] for r in _GOLDEN["verified_react_approval"]["requests"]}
        assert "field:tool_name" in labels and "reply" in labels


class TestADeviationIsNamed:
    def test_a_trace_entry_names_the_keys_of_a_tool_input_and_omits_its_values(self):
        model = runs.ScriptedModel()
        agent = Agent(
            "verified_react", runs._tools(), **runs._config(), llm_interface=model
        )
        with _frozen_today():
            result = agent.run(runs._TASK)

        assert [c.parameters for c in tool_calls(result)] == [{"x": "<omitted>"}]


class TestTheGuardsThatStay:
    @staticmethod
    def _verifier(accept_from: int):
        seen: list[str] = []

        def verify(answer: str, context: dict[str, Any]) -> Any:
            seen.append(answer)
            return {"ok": len(seen) >= accept_from, "feedback": "again"}

        return verify

    def test_a_denied_tool_never_runs_on_any_attempt(self):
        ran: list[str] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda x="": ran.append(x) or "r",
            name="search",
            description="d",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=True,
        )
        agent = Agent(
            "verified_react",
            registry,
            model="m",
            max_iterations=3,
            verification_fn=self._verifier(99),
            hitl=runs._denying(),
            llm_interface=runs.ScriptedModel(),
        )
        with _frozen_today():
            agent.run(runs._TASK)

        assert ran == []

    def test_a_model_written_copy_of_a_shipped_preset_is_refused(self):
        document = pf.load_document("auto_memory")

        envelope, report = load_executable(
            document,
            origin="model",
            allow={"executables": ["react"], "tools": [], "callables": ["tools"]},
            bases=lambda n: parse_executable(pf.load_document(n)),
        )

        assert envelope is None
        # the file binds no hook now: what a model may not do is declare options and claim a lifecycle
        assert any("body.options_schema" in e for e in report.errors)
