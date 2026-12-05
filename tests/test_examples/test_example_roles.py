"""The role examples, offline (plan 32019baf, step 35).

`basic/triage_persona`, `agents/role_models_per_phase` and `agents/research_write_send` are the
one place roles are shown end to end. Each example's `run.py` keeps its host side in importable
builders (`build_catalog`, `build_targets`, the approval callback), so these rows read the REAL
wiring of the example with scripted models and never run `main()` against a provider:

- each FSM file is clean under `check_fsm`, and under `check_fsm(catalog=)` against the catalog
  the example itself builds (so a role naming a connection, tool or approval the example's host
  code does not supply is red here, not at the first live run);
- the scripted path walks the example's own states, and the prompts carry the right role text;
- `role_models_per_phase`: each phase runs on the connection its role names;
- `research_write_send`: nothing is sent unless the approval says `y`: a denial, no terminal
  and any answer but `y` all leave the outbox empty.

The planted mutants are listed in the step log (progress.md of plan 32019baf).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FieldExtractionResponse,
    LLMUsage,
    ResponseGenerationResponse,
)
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
_CREW = "agents/research_write_send"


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


# ---------------------------------------------------------------------------------------
# research_write_send: Tier B, three delegated phases, one approval
# ---------------------------------------------------------------------------------------


class _Crew(LLMInterface):
    """One scripted model for every worker and the parent: a think turn names the tool its
    prompt lists, and stops once an observation or a denial exists (each phase runs one tool)."""

    def __init__(self) -> None:
        self.model = "scripted-crew"
        self.system: list[str] = []
        self.calls: list[str] = []

    def usage(self) -> LLMUsage:
        return LLMUsage(calls=len(self.calls))

    def _value(self, name: str, prompt: str) -> Any:
        self.system.append(prompt)
        stop = '"observations": []' not in prompt or "denied the call" in prompt
        searching = "search_notes" in prompt
        query = {"query": "atlas"}
        mail = {"to": "team@example.com", "subject": "Update", "body": "Hello"}
        return {
            "tool_name": "none"
            if stop
            else "search_notes"
            if searching
            else "send_email",
            "tool_input": {} if stop else query if searching else mail,
            "should_terminate": stop,
            "plan_steps": ["write the email"],
        }.get(name, "text")

    def extract_field(self, request):
        self.calls.append("extract_field")
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=self._value(request.field_name, request.system_prompt),
            confidence=1.0,
            reasoning="m",
            is_valid=True,
        )

    def extract_bulk_data(self, request):
        self.calls.append("extract_bulk_data")
        names = re.findall(r'- "(\w+)"', request.system_prompt)
        return DataExtractionResponse(
            extracted_data={n: self._value(n, request.system_prompt) for n in names}
        )

    def generate_response(self, request):
        self.calls.append("generate_response")
        return ResponseGenerationResponse(
            message="done", message_type="response", reasoning="m"
        )


class _Rig:
    def __init__(self, approve) -> None:
        self.module = _script(_CREW)
        self.llm = _Crew()
        self.asked: list[str] = []
        self.outbox: list[dict] = []

        def ask(request) -> bool:
            self.asked.append(request.tool_name)
            return bool(approve(request))

        self.api = API.from_file(
            str(_EXAMPLES / _CREW / "fsm.json"),
            llm_interface=self.llm,
            targets=self.module.build_targets(self.llm, "scripted"),
            roles=self.module.build_catalog(ask, self.outbox),
        )
        self.cid, _ = self.api.start_conversation({"task": "Write the status email."})
        self.api.run_until_terminal(self.cid, max_steps=80, max_seconds=120)
        self.data = self.api.get_data(self.cid)
        self.state = self.api.get_current_state(self.cid)

    def close(self) -> None:
        self.api.close()


@pytest.fixture
def rig():
    made: list[_Rig] = []

    def build(approve) -> _Rig:
        made.append(_Rig(approve))
        return made[-1]

    yield build
    for item in made:
        item.close()


class TestResearchWriteSend:
    def test_the_file_is_clean_alone_and_against_the_examples_own_catalog(self):
        definition = _definition(_CREW)
        assert check_fsm(definition, inputs=("task",)).errors == []
        catalog = _script(_CREW).build_catalog(lambda request: False, [])
        report = check_fsm(definition, inputs=("task",), catalog=catalog)
        assert report.errors == [] and report.warnings == []
        assert catalog.facts()["tools"]["send_email"]["requires_approval"] is True
        assert catalog.facts()["tools"]["search_notes"]["read_only"] is True
        assert catalog.facts()["approvals"] == {"console": "flagged"}

    def test_a_role_naming_a_tool_the_catalog_lacks_is_an_error(self):
        definition = _definition(_CREW)
        definition["roles"]["sender"]["tools"] = ["send_sms"]
        catalog = _script(_CREW).build_catalog(lambda request: False, [])
        report = check_fsm(definition, inputs=("task",), catalog=catalog)
        assert any("send_sms" in e for e in report.errors)

    def test_an_approved_send_runs_the_three_phases_and_records_one_email(self, rig):
        run = rig(lambda request: True)
        assert run.state == "done"
        for key in ("research_result", "write_result", "send_result"):
            assert run.data[key]["status"] == "ok", key
        assert run.asked == ["send_email"]
        assert [m["to"] for m in run.outbox] == ["team@example.com"]

    def test_a_denied_send_records_nothing_and_the_run_ends_failed(self, rig):
        """A denied call gives the agent no observation, so a react agent may not conclude
        (its think state needs one) and it runs to its iteration cap: the phase ends
        `aborted/budget_spent` and the parent takes its failure edge. Nothing was sent."""
        run = rig(lambda request: False)
        assert run.asked and set(run.asked) == {"send_email"}
        assert run.outbox == []
        assert run.state == "failed"
        assert run.data["send_result"]["status"] == "aborted"
        assert run.data["research_result"]["status"] == "ok"

    def test_each_phase_holds_only_the_tools_of_its_role(self, rig):
        run = rig(lambda request: True)
        prompts = run.llm.system
        research = [p for p in prompts if "A careful researcher" in p]
        writing = [p for p in prompts if "A plain-spoken writer" in p]
        sending = [p for p in prompts if "A cautious assistant" in p]
        assert research and writing and sending
        assert all("search_notes" in p and "send_email" not in p for p in research)
        assert all("send_email" not in p and "search_notes" not in p for p in writing)
        assert all("send_email" in p and "search_notes" not in p for p in sending)

    def test_the_read_only_tool_asks_nothing(self, rig):
        # the researcher ran a tool and no approval was asked for it
        run = rig(lambda request: True)
        assert "search_notes" not in run.asked

    def test_the_console_approval_denies_with_no_terminal(self, monkeypatch, capsys):
        module = _script(_CREW)
        request = _request(module)
        assert module.console_approval(request) is False  # pytest stdin is no tty
        assert "DENIED (no terminal to ask)" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("answer", "approved"),
        [("y\n", True), ("Y\n", True), ("yes\n", False), ("\n", False), ("n\n", False)],
    )
    def test_the_console_approval_approves_only_y(
        self, monkeypatch, capsys, answer, approved
    ):
        module = _script(_CREW)

        class _Terminal:
            def isatty(self) -> bool:
                return True

            def readline(self) -> str:
                return answer

        monkeypatch.setattr(sys, "stdin", _Terminal())
        assert module.console_approval(_request(module)) is approved
        capsys.readouterr()

    def test_main_with_no_terminal_sends_nothing(self, monkeypatch, capsys):
        module = _script(_CREW)
        crew = _Crew()
        monkeypatch.setattr(module, "LiteLLMInterface", lambda **_: crew)
        monkeypatch.setenv("LLM_MODEL", "ollama_chat/scripted")
        module.main()
        out = capsys.readouterr().out
        assert "DENIED (no terminal to ask)" in out
        assert "Outbox (simulated): empty, nothing was approved" in out
        assert "Extraction rate: 4/4" in out


def _request(module: ModuleType) -> Any:
    return module.ApprovalRequest(
        tool_name="send_email", parameters={"to": "team@example.com"}
    )
