"""Every public run-result type yields the one ``RunResult`` envelope (roadmap 0.16).

Plan ace7a8c8 step 11, decision D-047. A new public run type adds a row to
``ENVELOPE_ROWS``; ``CompileResult`` and the other
``*Result`` types are step or phase records, not runs, and are not listed.
"""

from __future__ import annotations

import copy

import pytest

from fsm_llm.agents.definitions import MetaBuilderResult
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.synthesis import synthesis_run_result
from fsm_llm.synthesis.constants import (
    REASONS,
    STATUS_ABORTED,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_RUNNING,
)

DIGEST = "a" * 64


ENVELOPE_ROWS = [
    ("MetaBuilderResult", lambda: MetaBuilderResult(artifact_type="fsm")),
    (
        "synthesis_result dict",
        lambda: synthesis_run_result(
            {"status": "ok", "procedure_id": DIGEST, "version": 1, "reason": None}
        ),
    ),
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


class TestSynthesisProjection:
    def _dict(self, status="ok", reason=None, procedure_id=DIGEST, version=3):
        return {
            "status": status,
            "procedure_id": procedure_id,
            "version": version,
            "reason": reason,
        }

    def test_every_status_string(self, subtests):
        for wire, status in [
            (STATUS_OK, Status.OK),
            (STATUS_FAILED, Status.FAILED),
            (STATUS_ABORTED, Status.ABORTED),
            (STATUS_RUNNING, Status.RUNNING),
        ]:
            with subtests.test(wire=wire, status=status):
                assert synthesis_run_result(self._dict(wire)).status is status

    def test_every_reason_code(self, subtests):
        for code in REASONS:
            with subtests.test(code=code):
                result = synthesis_run_result(self._dict("failed", code))
                assert result.reason is Reason(code)
                assert result.success is False

    def test_the_run_that_has_not_picked_a_procedure_has_no_identity(self):
        result = synthesis_run_result(self._dict("running", None, None, None))
        assert result.identity == Identity()
        assert result.status is Status.RUNNING

    def test_the_procedure_digest_is_the_instance_identity(self):
        result = synthesis_run_result(self._dict())
        assert result.identity.instance_identity == DIGEST
        assert result.identity.template_identity is None
        assert result.detail == {"version": 3}
        assert result.outputs == {}
        assert result.handle is None

    def test_the_dict_is_read_never_changed(self):
        wire = self._dict("failed", "compile_failed")
        before = copy.deepcopy(wire)
        synthesis_run_result(wire)
        assert wire == before

    def test_an_unknown_status_is_refused(self):
        with pytest.raises(ValueError, match="status"):
            synthesis_run_result(self._dict("done"))

    def test_a_missing_status_is_refused(self):
        with pytest.raises(ValueError, match="status"):
            synthesis_run_result({"procedure_id": DIGEST})

    def test_an_unknown_reason_is_refused(self):
        with pytest.raises(ValueError, match="reason"):
            synthesis_run_result(self._dict("failed", "because"))

    def test_a_non_mapping_is_refused(self):
        with pytest.raises(TypeError):
            synthesis_run_result("ok")  # type: ignore[arg-type]

    def test_the_function_lives_in_neither_runner_nor_library(self):
        assert synthesis_run_result.__module__ == "fsm_llm.synthesis.results"
