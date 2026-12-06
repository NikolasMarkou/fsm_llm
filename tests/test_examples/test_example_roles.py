"""The role examples, offline (plan 32019baf, step 35).

`basic/triage_persona` and `agents/role_models_per_phase` are the
one place roles are shown end to end (`agents/research_write_send`, a Tier B example that ran
delegated patterns as roles, was deleted with delegated mode: plan 984b4c50 step 4). Each example's `run.py` keeps its host side in importable
builders (`build_catalog`, `build_targets`, the approval callback), so these rows read the REAL
wiring of the example with scripted models and never run `main()` against a provider:

- each FSM file is clean under `check_fsm`, and under `check_fsm(catalog=)` against the catalog
  the example itself builds (so a role naming a connection, tool or approval the example's host
  code does not supply is red here, not at the first live run);
- the scripted path walks the example's own states, and the prompts carry the right role text;
- `role_models_per_phase`: each phase runs on the connection its role names;

The planted mutants are listed in the step log (progress.md of plan 32019baf).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.llm import LLMInterface
from fsm_llm.testing import (
    PromptGroundedLLM,
    ScriptedLLM,
    ScriptedUser,
    assert_path,
    state_in_prompt,
)

pytestmark = pytest.mark.examples

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_TRIAGE = "basic/triage_persona"
_MODELS = "agents/role_models_per_phase"


def _definition(example: str) -> dict[str, Any]:
    return json.loads((_EXAMPLES / example / "fsm.json").read_text(encoding="utf-8"))


def _script(example: str) -> ModuleType:
    """Import the example's `run.py` (nothing runs: `main()` sits behind `__main__`)."""
    path = _EXAMPLES / example / "run.py"
    spec = importlib.util.spec_from_file_location(
        "example_" + example.replace("/", "_"), path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _api(example: str, llm: LLMInterface, **kwargs: Any) -> API:
    return API.from_file(
        str(_EXAMPLES / example / "fsm.json"), llm_interface=llm, **kwargs
    )


# ---------------------------------------------------------------------------------------
# triage_persona: persona-only roles, no catalog
# ---------------------------------------------------------------------------------------


class TestTriagePersona:
    def test_the_file_is_clean_and_every_role_is_persona_only(self):
        definition = _definition(_TRIAGE)
        report = check_fsm(definition)
        assert report.errors == [] and report.warnings == []
        assert set(definition["roles"]) == {"greeter", "billing", "tech"}
        for name, role in definition["roles"].items():
            assert set(role) <= {"persona", "instructions"}, name

    def test_no_default_version_is_written_so_the_default_applies(self):
        assert "version" not in _definition(_TRIAGE)

    def test_it_runs_with_no_catalog_and_each_phase_speaks_as_its_role(self):
        llm = ScriptedLLM(
            extraction_data={"issue_area": "billing", "issue_resolved": True},
            default_response="ok",
        )
        api = _api(_TRIAGE, llm)  # no `roles=`
        run = ScriptedUser(["I was charged twice", "That is all, thanks"]).run(api)
        assert_path(run, ["greet", "billing", "wrap_up"])
        assert run.ended is True
        greeting, billing, closing = (
            r.system_prompt for r in llm.calls("generate_response")
        )
        assert state_in_prompt(greeting) == "greet" and "Maya" in greeting
        assert state_in_prompt(billing) == "billing" and "Omar" in billing
        assert state_in_prompt(closing) == "wrap_up" and "Maya" in closing
        assert "Omar" not in greeting and "Lena" not in billing

    def test_the_tech_branch_reaches_the_tech_persona(self):
        llm = ScriptedLLM(
            extraction_data={"issue_area": "tech", "issue_resolved": True},
            default_response="ok",
        )
        run = ScriptedUser(["The app crashes", "Fixed, thanks"]).run(_api(_TRIAGE, llm))
        assert_path(run, ["greet", "tech", "wrap_up"])
        assert any("Lena" in r.system_prompt for r in llm.calls("generate_response"))

    def test_main_prints_each_state_with_its_role(self, monkeypatch, capsys):
        module = _script(_TRIAGE)
        llm = ScriptedLLM(
            extraction_data={"issue_area": "billing", "issue_resolved": True},
            default_response="ok",
        )

        class _Offline:
            @staticmethod
            def from_file(path, **_):
                return API.from_file(path, llm_interface=llm)

        monkeypatch.setattr(module, "API", _Offline)
        monkeypatch.setenv("LLM_MODEL", "ollama_chat/scripted")
        module.main()
        out = capsys.readouterr().out
        assert "[greet / role greeter]" in out
        assert "[billing / role billing]" in out
        assert "[wrap_up / role greeter]" in out
        assert "States visited: greet -> billing -> wrap_up" in out
        assert "Extraction rate: 2/2" in out


# ---------------------------------------------------------------------------------------
# role_models_per_phase: a connection per phase
# ---------------------------------------------------------------------------------------


def _models_catalog(cheap: LLMInterface, strong: LLMInterface) -> RoleCatalog:
    """The example's own connection NAMES, bound to scripted interfaces."""
    names = _script(_MODELS).build_catalog("m", "m", None).facts()["connections"]
    assert sorted(names) == ["cheap", "strong"]
    return RoleCatalog({"cheap": cheap, "strong": strong})


def _grounded(replies: dict[str, str]) -> PromptGroundedLLM:
    # `SENDIT` appears only in the second message, so the topic comes first and the move later
    return PromptGroundedLLM(
        facts={
            "topic": ("tea against coffee", "tea"),
            "ready_for_review": (True, "SENDIT"),
        },
        responses=replies,
    )


class TestRoleModelsPerPhase:
    def test_the_file_is_clean_alone_and_against_the_examples_own_catalog(self):
        definition = _definition(_MODELS)
        assert check_fsm(definition).errors == []
        catalog = _script(_MODELS).build_catalog("m", "m", None)
        report = check_fsm(definition, catalog=catalog)
        assert report.errors == [] and report.warnings == []

    def test_a_role_naming_a_connection_the_catalog_lacks_is_an_error(self):
        definition = _definition(_MODELS)
        definition["roles"]["reviewer"]["model"] = "stronger"
        catalog = _script(_MODELS).build_catalog("m", "m", None)
        assert any(
            "stronger" in e for e in check_fsm(definition, catalog=catalog).errors
        )

    def test_each_phase_runs_on_the_connection_its_role_names(self):
        cheap = _grounded({"draft": "A draft.", "review": "WRONG MODEL"})
        strong = _grounded({"draft": "WRONG MODEL", "review": "The improved note."})
        api = _api(
            _MODELS,
            ScriptedLLM(default_response="own"),
            roles=_models_catalog(cheap, strong),
        )
        run = ScriptedUser(["A note on tea please", "SENDIT"]).run(api)
        assert_path(run, ["draft", "draft", "review"])
        assert run.replies == ("A draft.", "The improved note.")
        # the cheap connection served the greeting and the draft phase, extraction included
        assert [
            state_in_prompt(r.system_prompt) for r in cheap.calls("generate_response")
        ] == ["draft", "draft"]
        assert cheap.calls("extract_field") or cheap.calls("extract_bulk_data")
        # the strong connection served the review reply only, and nothing else
        assert [
            state_in_prompt(r.system_prompt) for r in strong.calls("generate_response")
        ] == ["review"]
        assert not strong.calls("extract_field") and not strong.calls(
            "extract_bulk_data"
        )

    def test_the_role_text_reaches_the_phase_prompt(self):
        cheap = _grounded({"draft": "A draft."})
        strong = _grounded({"review": "Better."})
        api = _api(
            _MODELS,
            ScriptedLLM(default_response="own"),
            roles=_models_catalog(cheap, strong),
        )
        ScriptedUser(["A note on tea please", "SENDIT"]).run(api)
        draft = cheap.calls("generate_response")[-1].system_prompt
        review = strong.calls("generate_response")[-1].system_prompt
        assert "quick drafter" in draft and "strict reviewer" not in draft
        assert "strict reviewer" in review and "quick drafter" not in review

    def test_strong_model_falls_back_to_the_one_model_and_never_to_a_default(
        self, monkeypatch, capsys
    ):
        module = _script(_MODELS)
        seen: list[str] = []

        class _Offline(ScriptedLLM):
            def __init__(self, model, **_):
                super().__init__(
                    extraction_data={"topic": "tea", "ready_for_review": True},
                    default_response="ok",
                )
                seen.append(model)

        monkeypatch.setattr(module, "LiteLLMInterface", _Offline)

        class _OfflineAPI:
            @staticmethod
            def from_file(path, roles, **_):
                return API.from_file(
                    path, llm_interface=ScriptedLLM(default_response="own"), roles=roles
                )

        monkeypatch.setattr(module, "API", _OfflineAPI)
        monkeypatch.setenv("LLM_MODEL", "ollama_chat/small")
        monkeypatch.delenv("LLM_MODEL_STRONG", raising=False)
        module.main()
        out = capsys.readouterr().out
        assert "strong connection: ollama_chat/small" in out
        assert "connections used this turn" in out
        assert set(seen) == {"ollama_chat/small"}

        seen.clear()
        monkeypatch.setenv("LLM_MODEL_STRONG", "  ollama_chat/large ")
        module.main()
        assert "strong connection: ollama_chat/large" in capsys.readouterr().out
        assert set(seen) == {"ollama_chat/small", "ollama_chat/large"}
