"""``MetaBuilderAgent.get_draft`` (plan 030aea07, step 4, D-005) and the ``--strict`` report rule.

``get_draft`` reads the finished build back as a frozen copy (the seam the design session reads).
Driven through ``ScriptedMetaLLM``: no model, no network.
"""

from __future__ import annotations

from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.definitions import MetaBuilderConfig

from .conftest import ScriptedMetaLLM
from .test_meta_fsm import _clean, _hollow


def _agent(llm: ScriptedMetaLLM, **config) -> MetaBuilderAgent:
    config.setdefault("max_repair_rounds", 0)
    return MetaBuilderAgent(MetaBuilderConfig(model="m", **config), llm_interface=llm)


def _built(llm: ScriptedMetaLLM, request: str = "a bot that asks a size"):
    agent = _agent(llm)
    agent.start(request)
    assert agent.send("build it").startswith("Build complete!")
    return agent


class TestGetDraft:
    def test_before_any_build_it_is_none(self):
        agent = _agent(ScriptedMetaLLM())
        assert agent.get_draft() is None
        agent.start("a bot that asks a size")
        assert agent.get_draft() is None  # collecting is not a build

    def test_it_makes_no_model_call(self):
        llm = ScriptedMetaLLM(builds=[_clean()])
        agent = _built(llm)
        before = len(llm.requests), len(llm.replies)
        agent.get_draft()
        assert (len(llm.requests), len(llm.replies)) == before


class TestStrictInTheReport:
    def test_the_report_names_strict_and_whether_it_failed(self):
        from fsm_llm.meta.output import build_report, strict_failed

        llm = ScriptedMetaLLM(builds=[_hollow()])
        result = _agent(llm).run("a bot with two states")
        assert result.validation_warnings
        assert strict_failed(result, strict=True) and not strict_failed(
            result, strict=False
        )
        assert build_report(result, model=None, saved_to=None, strict=True)[
            "strict"
        ] == {"enabled": True, "failed": True}
        assert build_report(result, model=None, saved_to=None)["strict"] == {
            "enabled": False,
            "failed": False,
        }
