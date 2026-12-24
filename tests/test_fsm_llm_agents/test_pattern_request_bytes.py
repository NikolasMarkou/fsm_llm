"""The requests each built-in pattern sends to a scripted model.

Do NOT regenerate the fixture to make a failure go away: a difference is a pattern that now sends
the model different bytes (STOP IF 2 of the plan).
"""

from __future__ import annotations

import json

from tests import pattern_runs as runs
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH, REQUEST_BYTES_PATH

_GOLDEN = json.loads(REQUEST_BYTES_PATH.read_text(encoding="utf-8"))
_GRAPH = json.loads(GRAPH_REQUEST_BYTES_PATH.read_text(encoding="utf-8"))


class TestGoldenFixture:
    def test_the_fixture_covers_every_case_but_native_fc(self):
        expected = {name for name, case in runs.CASES().items() if not case.native}
        assert set(_GOLDEN) == expected

    def test_every_recorded_request_is_a_hash_of_a_known_call(self):
        for name, row in _GOLDEN.items():
            assert row["requests"], name
            for request in row["requests"]:
                assert request["call"] in {
                    "extract_field",
                    "extract_bulk_data",
                    "generate_response",
                }
                assert len(request["sha256"]) == 64

    def test_the_flows_reached_their_tool_and_reply_steps(self):
        reached = {
            name: {r["label"] for r in row["requests"]} for name, row in _GOLDEN.items()
        }
        assert "field:plan_blueprint" in {
            r["label"] for r in _GRAPH["rewoo"]["requests"]
        }
        assert "field:tool_calls" in reached["parallel_react"]
        assert "field:plan_steps" in {
            r["label"] for r in _GRAPH["plan_execute"]["requests"]
        }
        for name, labels in reached.items():
            assert "reply" in labels, name


class TestGoldenRequests:
    def test_a_different_clock_day_sends_the_same_bytes(self, monkeypatch):
        """The prompt names today's date: the harness freezes it, so no day moves a hash."""
        import datetime

        real = datetime.date

        class _Later(real):
            @classmethod
            def today(cls):
                return real(2031, 1, 2)

        monkeypatch.setattr(datetime, "date", _Later)
        assert (
            runs.run_case("parallel_react")["requests"]
            == _GOLDEN["parallel_react"]["requests"]
        )


def _texts(name: str) -> list[str]:
    """The text of every request the scripted model of case *name* received (not hashed)."""
    case = {**runs.CASES(), **runs.agent_cases(), **runs.preset_agent_cases()}[name]
    model = runs.make_model(case)
    agent = case.build(model)
    agent.run(case.task)
    return [
        runs.normalise(json.dumps(request, sort_keys=True))
        for _call, request in model.log
    ]


class TestTheBlindSpotsAreCovered:
    """A case that never reached the text it guards would pass a wrong golden: check it did."""

    def test_the_three_custom_personas_reach_the_model(self):
        joined = " ".join(_texts("debate_personas"))

        for persona in (
            "cautious systems engineer",
            "bold product designer",
            "neutral technical editor",
        ):
            assert persona in joined
