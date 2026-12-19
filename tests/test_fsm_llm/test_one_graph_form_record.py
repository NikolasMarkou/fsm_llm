"""The form record helper (plan 31d45e86, step 5, D-017).

``form_record`` is the one place the shared record shape is written: ``status`` and ``state``
are always present, ``reason`` and ``value`` only when they are not ``None`` (an absent key
means null), then the form's own keys. The ``call`` kind builds its records through it and its
output is the same bytes as before, because those records are rendered into prompts.
"""

from __future__ import annotations

import json

import pytest

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMDefinition, handler_only_names
from fsm_llm.core.definitions.results import form_record
from fsm_llm.engine.kinds.call_records import final_record, refuse
from tests.test_fsm_llm.test_call_executor import (
    _at_the_call,
    _initial_call,
    _record,
    _Resolver,
)
from tests.test_fsm_llm.test_call_state import _call, _parent


class TestTheHelperContract:
    def test_none_reason_and_none_value_are_omitted_not_null(self):
        record = form_record("work", Status.OK, None, None)
        assert "reason" not in record
        assert "value" not in record

    def test_a_falsy_value_that_is_not_none_is_kept(self, subtests):
        for value in [0, "", False, [], {}, 0.0]:
            with subtests.test(value=value):
                record = form_record("work", Status.OK, None, value)
                assert record["value"] == value
                assert type(record["value"]) is type(value)

    def test_a_state_extra_is_refused(self):
        with pytest.raises(ValueError, match="state"):
            form_record("work", Status.OK, **{"state": "other"})


class TestTheCallRecordsAreUnchanged:
    def test_a_final_record_keeps_its_null_reason_and_its_order(self):
        record = final_record("work", Status.OK, None, "t", "tt", "ii")
        assert list(record) == [
            "status",
            "state",
            "reason",
            "target",
            "template_identity",
            "instance_identity",
        ]
        assert json.dumps(record) == (
            '{"status": "ok", "state": "work", "reason": null, "target": "t", '
            '"template_identity": "tt", "instance_identity": "ii"}'
        )

    def test_a_failed_record_carries_its_reason_in_the_same_place(self):
        record = final_record(
            "work", Status.FAILED, Reason.UNKNOWN_TARGET, None, None, None
        )
        assert json.dumps(record) == (
            '{"status": "failed", "state": "work", "reason": "unknown_target", '
            '"target": null, "template_identity": null, "instance_identity": null}'
        )

    def test_a_refusal_has_no_value_key(self):
        extracted = refuse(
            "call_result", "unknown_target", state_id="work"
        ).extracted_data
        assert "value" not in extracted["call_result"]

    async def test_a_refused_record_is_the_old_shape_and_handler_only(self):
        api, cid, frame, *_ = await _at_the_call(
            _call(target="no.such.id"), resolver=_Resolver()
        )
        await api.aadvance(cid)
        record = _record(api, frame)
        assert list(record) == [
            "status",
            "state",
            "reason",
            "target",
            "template_identity",
            "instance_identity",
        ]
        assert "value" not in record
        parent = FSMDefinition(**_initial_call(_parent(_call(target="no.such.id"))))
        assert "call_result" in handler_only_names(parent)
