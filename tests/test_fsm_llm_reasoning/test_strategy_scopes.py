"""Every state of the eight chat strategies declares what it reads (plan 276ef57a step 22, D-048).

A 27b run of ``reasoning.hybrid`` ended on "the system prompt is 34605 characters but a request
carries at most 30000": no state had a ``context_scope``, so every prompt of a seven state run
carried every earlier key, and the keys a turn extracted were shown twice (``<extracted_data>`` and
``<current_context>``). The rule of the files: ``read_keys`` is the four problem keys the
orchestrator passes plus the declared keys of the two states before the state, never its own.
``hybrid`` has its own windows. Two kinds of rows: the structure of the files (a typo in a key,
a missing scope, an own key read) and a verbose scripted model (every field a 2300 character
text) that must finish every strategy under the cap.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import PROMPT_MAX_CHARS, DataExtractionResponse
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.reasoning.executables import strategy_id
from fsm_llm.reasoning.strategy_files import load_fsm
from fsm_llm.testing import ScriptedLLM
from fsm_llm.testing.doubles import state_in_prompt

CHAT = (
    "abductive",
    "analogical",
    "analytical",
    "creative",
    "critical",
    "deductive",
    "hybrid",
    "inductive",
)
PROBLEM = ["problem_statement", "problem_components", "constraints", "problem_type"]
#: how many states back a state reads, per hybrid state in file order (D-048): the refinement loop
#: re-enters the first one, which also reads the evaluation it was sent back with.
#: keys a state reads BEYOND its window because its own instruction text names them (D-080 of plan
#: 276ef57a, step 20.1: "the main claims", "the arguments", "relationships"), after the window keys.
#: A scan of the eight files by instruction text finds no other (`test_no_instruction_names_an_unread_key`).
EXTRA_READS = {
    ("analytical", "integrate_findings"): ["relationships"],
    ("critical", "consider_alternatives"): ["claims", "arguments"],
    ("critical", "form_judgment"): ["claims", "arguments"],
}
HYBRID_WINDOWS = {
    "identify_components": 0,
    "apply_analytical": 1,
    "apply_logical": 2,
    "apply_creative": 2,
    "critical_evaluation": 3,
    "integrate_solution": 4,
    "finalize_hybrid": 1,
}


def _keys(state: dict[str, Any]) -> list[str]:
    return list(state.get("required_context_keys") or [])


def _reads(name: str) -> dict[str, list[str]]:
    return {
        state_id: list(state["context_scope"]["read_keys"])
        for state_id, state in load_fsm(name)["states"].items()
    }


class TestTheFiles:
    @pytest.mark.parametrize("name", CHAT)
    def test_every_state_declares_what_it_reads(self, name: str) -> None:
        for state_id, state in load_fsm(name)["states"].items():
            scope = state.get("context_scope")
            assert scope and scope["read_keys"], f"{name}.{state_id} has no read_keys"

    @pytest.mark.parametrize("name", CHAT)
    def test_the_problem_keys_come_first(self, name: str) -> None:
        for state_id, reads in _reads(name).items():
            assert reads[: len(PROBLEM)] == PROBLEM, f"{name}.{state_id}"

    @pytest.mark.parametrize("name", CHAT)
    def test_a_state_never_reads_its_own_keys(self, name: str) -> None:
        # its own keys reach Pass 2 through <extracted_data>: reading them shows a text twice
        for state_id, state in load_fsm(name)["states"].items():
            assert not set(_keys(state)) & set(_reads(name)[state_id]), state_id

    @pytest.mark.parametrize("name", CHAT)
    def test_every_key_read_is_declared_by_a_state_of_the_file(self, name: str) -> None:
        states = load_fsm(name)["states"]
        declared = {key for state in states.values() for key in _keys(state)}
        for state_id, reads in _reads(name).items():
            assert set(reads[len(PROBLEM) :]) <= declared, f"{name}.{state_id}"
            assert len(set(reads)) == len(reads), f"{name}.{state_id} repeats a key"

    @pytest.mark.parametrize("name", [n for n in CHAT if n != "hybrid"])
    def test_a_chain_state_reads_the_two_states_before_it(self, name: str) -> None:
        states = load_fsm(name)["states"]
        order = list(states)
        for index, state_id in enumerate(order):
            before = [
                k for s in order[max(0, index - 2) : index] for k in _keys(states[s])
            ]
            extra = EXTRA_READS.get((name, state_id), [])
            assert _reads(name)[state_id][len(PROBLEM) :] == before + extra, (
                f"{name}.{state_id}"
            )

    @pytest.mark.parametrize("name", CHAT)
    def test_no_instruction_names_an_unread_key(self, name: str) -> None:
        """A key an EARLIER state wrote and this state's own instruction text names is in its
        read keys (review of iteration 2, concern 5: `integrate_findings` says "relationships",
        `form_judgment` "the main claims" and "the arguments", and read none of them)."""
        import re

        states = load_fsm(name)["states"]
        written: set[str] = set()
        for state_id, state in states.items():
            text = " ".join(
                str(state.get(f) or "")
                for f in (
                    "description",
                    "purpose",
                    "extraction_instructions",
                    "response_instructions",
                )
            )
            reads = set(_reads(name)[state_id])
            for key in sorted(written - reads):
                pattern = r"\b" + re.escape(key).replace("_", "[_ ]") + r"\b"
                assert not re.search(pattern, text, re.I), (
                    f"{name}.{state_id} names {key!r} and does not read it"
                )
            written |= set(_keys(state))

    def test_hybrid_reads_the_windows_it_names(self) -> None:
        states = load_fsm("hybrid")["states"]
        order = list(states)
        assert list(HYBRID_WINDOWS) == order
        for index, state_id in enumerate(order):
            width = HYBRID_WINDOWS[state_id]
            before = [k for s in order[index - width : index] for k in _keys(states[s])]
            extra = ["evaluation_results"] if state_id == "identify_components" else []
            assert _reads("hybrid")[state_id][len(PROBLEM) :] == before + extra

    def test_the_orchestrator_the_classifier_and_the_calculator_declare_none(
        self,
    ) -> None:
        for name in ("orchestrator", "classifier", "simple_calculator"):
            for state in load_fsm(name)["states"].values():
                assert "context_scope" not in state


# ---- a verbose model --------------------------------------------------------------------------


def _text(key: str, chars: int) -> str:
    base = f"{key} considered at length. "
    return (base * (chars // len(base) + 1))[:chars]


class _Verbose(ScriptedLLM):
    """A model that answers every field with ``chars`` characters and the bulk pass with nothing."""

    def __init__(self, chars: int) -> None:
        super().__init__(
            extraction_data={}, default_response=_text("reply", chars // 3)
        )
        self.chars = chars

    def extract_field(self, request: Any) -> Any:
        assert self.extraction_data is not None
        self.extraction_data[request.field_name] = _text(request.field_name, self.chars)
        return super().extract_field(request)

    def extract_bulk_data(self, request: Any) -> DataExtractionResponse:
        self.call_history.append(("extract_bulk_data", request))
        return DataExtractionResponse(extracted_data={})

    def prompts(self) -> list[str]:
        return [request.system_prompt for _, request in self.call_history]


def _run(name: str, chars: int) -> tuple[Any, _Verbose]:
    registry = ExecutableRegistry()
    registry.load_sources()
    llm = _Verbose(chars)
    result = registry.get(strategy_id(name)).run(
        {"problem_statement": "Why does the team ship late every sprint?"},
        context=RunContext(llm_interface=llm, registry=registry),
    )
    return result, llm


class TestAVerboseModelFinishesEveryStrategy:
    @pytest.mark.parametrize("name", CHAT)
    def test_a_run_with_2300_character_answers_ends_ok_under_the_cap(
        self, name: str
    ) -> None:
        """The case of the 27b: answers of about 2300 characters. On the parent six of these eight
        ended ``failed/provider_error`` at the cap. Kills: a strategy file without its scopes."""
        result, llm = _run(name, 2300)
        assert (result.status, result.reason) == (Status.OK, None), result.detail
        assert max(map(len, llm.prompts())) < PROMPT_MAX_CHARS

    @pytest.mark.parametrize("name", CHAT)
    def test_a_run_with_1800_character_answers_keeps_a_fifth_of_the_cap_free(
        self, name: str
    ) -> None:
        _, llm = _run(name, 1800)
        assert max(map(len, llm.prompts())) <= PROMPT_MAX_CHARS * 5 // 6

    def test_the_last_state_of_hybrid_shows_each_text_once(self) -> None:
        """``final_hybrid_solution`` reaches the prompt of ``finalize_hybrid`` through
        ``<extracted_data>`` only (its own key is not read), ``integrated_solution`` through
        ``<current_context>`` only. On the parent the first was shown twice and the 2326 character
        text of the live run five times. Kills: a scope that reads its own key."""
        result, llm = _run("hybrid", 2300)
        assert result.status is Status.OK
        prompt = next(
            r.system_prompt
            for method, r in llm.call_history
            if method == "generate_response"
            and state_in_prompt(r.system_prompt) == "finalize_hybrid"
        )
        assert prompt.count(_text("final_hybrid_solution", 2300)) == 1
        assert prompt.count(_text("reasoning_synthesis", 2300)) == 1
        assert prompt.count(_text("integrated_solution", 2300)) == 1
        assert "problem_aspects" not in prompt  # three states back: not read
