"""Every state of the eight chat strategies declares what it reads."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.reasoning.strategy_files import load_fsm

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


def _keys(state: dict[str, Any]) -> list[str]:
    return list(state.get("required_context_keys") or [])


def _reads(name: str) -> dict[str, list[str]]:
    return {
        state_id: list(state["context_scope"]["read_keys"])
        for state_id, state in load_fsm(name)["states"].items()
    }


class TestTheFiles:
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

    def test_the_orchestrator_the_classifier_and_the_calculator_declare_none(
        self,
    ) -> None:
        for name in ("orchestrator", "classifier", "simple_calculator"):
            for state in load_fsm(name)["states"].values():
                assert "context_scope" not in state
