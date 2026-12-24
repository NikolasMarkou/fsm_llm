"""Every public run-result type yields the one ``RunResult`` envelope."""

from __future__ import annotations

from fsm_llm.core.codes import Status
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.meta.definitions import MetaBuilderResult

DIGEST = "a" * 64


ENVELOPE_ROWS = [
    ("MetaBuilderResult", lambda: MetaBuilderResult(artifact_type="fsm")),
]


class TestEveryRunTypeYieldsTheEnvelope:
    def test_the_projection_is_a_run_result(self, subtests):
        for name, build in ENVELOPE_ROWS:
            with subtests.test(name=name, build=build):
                produced = build()
                result = (
                    produced.run_result()
                    if hasattr(produced, "run_result")
                    else produced
                )
                assert isinstance(result, RunResult), name
                assert isinstance(result.identity, Identity), name
                assert result.success == (result.status is Status.OK), name
