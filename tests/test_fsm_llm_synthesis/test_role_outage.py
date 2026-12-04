"""The outage watch of ``settle`` counts the role connections of the host's catalog (plan
32019baf, step 13).

A pushed child whose state wears a role with a model has its extraction and reply served by a
connection of the ``RoleCatalog``, a second interface with its own meter. The watch of the
synthesize executor takes the provider-error position at the push; with only the API's interface
in it, an outage on the role connection would read as a stuck child (``budget_spent``) and the
procedure would be blamed for the provider. A model-written procedure can never carry a role
(G5 refuses it), so the child here is built by hand and the executor's own runnable check, which
runs those gates again, is stepped over: the row is about the meter, not the gate.
"""

import copy
from typing import Any

from fsm_llm import RoleCatalog
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.engine.api.conversation import API
from fsm_llm.synthesis import (
    FSMLibrary,
    FSMSynthesizer,
    Procedure,
    SynthesisPolicy,
    SynthesizeExecutor,
    digest_of,
)
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_synthesis.conftest import ScriptedRunnerLLM
from tests.test_fsm_llm_synthesis.rig import CONTEXT, REPLIES, ExecutorDriver, make_host


class _Trusting(SynthesizeExecutor):
    """The executor with the stored-procedure gate stepped over (a role is a G5 refusal)."""

    def _unrunnable(self, procedure: Any, config: Any) -> None:
        return None


def _child(valid_fsm: dict[str, Any]) -> dict[str, Any]:
    data = copy.deepcopy(valid_fsm)
    data["roles"] = {"ra": {"model": "conn_a"}}
    data["states"]["ask"]["role"] = "ra"
    return data


def _run(
    valid_fsm: dict[str, Any],
    tmp_path: Any,
    role_llm: ScriptedLLM,
) -> dict[str, Any]:
    cheap = ScriptedRunnerLLM({"answer": "42"}, dict(REPLIES))
    synth = FSMSynthesizer(
        ScriptedLLM([], model="compiler"),
        policy=SynthesisPolicy(max_turns=3),
        library=FSMLibrary(tmp_path / "lib"),
    )
    definition = FSMDefinition.model_validate(_child(valid_fsm))
    served = Procedure(digest_of(definition), definition, None, "compiled")
    synth.obtain = lambda *a, **k: served  # type: ignore[method-assign]
    api = API.from_definition(
        definition=make_host(),
        llm_interface=cheap,
        executors=[_Trusting(synth)],
        roles=RoleCatalog({"conn_a": role_llm}),
    )
    conv, _ = api.start_conversation(CONTEXT)
    ExecutorDriver(api).run(conv, max_steps=30)
    return api.get_data(conv)["synthesis_result"]


class TestAnOutageOnARoleConnection:
    def test_a_failing_role_connection_is_a_provider_error_not_a_stuck_child(
        self, valid_fsm, tmp_path
    ):
        role_llm = ScriptedLLM(extraction_data=None, default_response="Ask")
        result = _run(valid_fsm, tmp_path, role_llm)

        assert role_llm.usage().errors > 0  # the role interface really failed
        assert (result["status"], result["reason"]) == ("aborted", "provider_error")

    def test_the_same_run_with_no_outage_stays_budget_spent(self, valid_fsm, tmp_path):
        role_llm = ScriptedLLM(extraction_data={}, default_response="Ask")
        result = _run(valid_fsm, tmp_path, role_llm)

        assert role_llm.usage().errors == 0
        assert (result["status"], result["reason"]) == ("aborted", "budget_spent")

    def test_errors_of_the_role_connection_from_before_the_push_do_not_count(
        self, valid_fsm, tmp_path
    ):
        from fsm_llm.llm.usage import _meter_of

        role_llm = ScriptedLLM(extraction_data={}, default_response="Ask")
        for _ in range(5):
            _meter_of(role_llm).record_error("extract")
        result = _run(valid_fsm, tmp_path, role_llm)

        assert (result["status"], result["reason"]) == ("aborted", "budget_spent")

    def test_a_working_role_connection_finishes_the_run(self, valid_fsm, tmp_path):
        role_llm = ScriptedLLM(extraction_data={"answer": "42"}, default_response="Ask")
        result = _run(valid_fsm, tmp_path, role_llm)

        assert (result["status"], result["reason"]) == ("ok", None)
