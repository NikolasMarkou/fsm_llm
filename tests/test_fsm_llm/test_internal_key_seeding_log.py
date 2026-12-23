"""Seeding an internal-prefix key does not warn (plan 0068b055, step 12.29).

Live evidence (findings/live-runs-3.md Defect 4): with library logging on, every
agent run printed ``Context update contains internal-prefix key:
'_max_iterations'``. The warning sat in ``FSMContext.update``. Every caller of
``update`` that can reach it writes a key BY NAME through a public write path:

* ``FSMManager.start_conversation`` seeding ``initial_context`` (agents seed
  their own ``_max_iterations`` etc.; ``push_fsm`` seeds inherited context);
* ``FSMManager.update_conversation_context`` (``API.update_context``: the HITL
  grant, the reasoning push flag, the meta-builder artifact).

The ACCIDENTAL write path never reaches ``update``'s warning: an extraction
result goes through ``clean_context_keys`` (internal keys dropped). So the line
was noise on every documented path and a signal on none. These tests pin that,
and pin the place where the signal really lives.
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from fsm_llm import API
from fsm_llm.testing import MockLLM2Interface


def _fsm() -> dict[str, Any]:
    return {
        "name": "seed",
        "description": "seeding probe",
        "initial_state": "a",
        "persona": "p",
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "conversation": {
                    "purpose": "ask",
                    "response_instructions": "Reply.",
                    "field_extractions": [
                        {
                            "field_name": "mood",
                            "field_type": "str",
                            "extraction_instructions": "The user's mood.",
                        }
                    ],
                },
                "transitions": [{"target_state": "b", "description": "go"}],
            },
            "b": {
                "id": "b",
                "description": "b",
                "conversation": {
                    "purpose": "end",
                    "response_instructions": "Bye.",
                },
            },
        },
    }


def _warnings(run: Any) -> list[str]:
    """Run ``run()`` with the library logger on; return the WARNING texts."""
    records: list[str] = []
    sink = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
    logger.enable("fsm_llm")
    try:
        run()
    finally:
        logger.disable("fsm_llm")
        logger.remove(sink)
    return records


def _internal_warnings(records: list[str]) -> list[str]:
    return [r for r in records if "internal-prefix" in r]


def _api(**kw: Any) -> API:
    return API.from_definition(
        _fsm(), llm_interface=MockLLM2Interface(extraction_data={"mood": "ok"}), **kw
    )


class TestTheSignalStaysWhereItIs:
    """The write paths beside seeding: unchanged by the removal above."""

    def test_a_host_write_of_an_internal_key_is_quiet_and_stored(self):
        api = _api()
        cid, _ = api.start_conversation()

        records = _warnings(lambda: api.update_context(cid, {"_replan_count": 2}))

        assert _internal_warnings(records) == []
        raw = api.fsm_manager.copy_raw_context_data(api.get_sub_conversation_id(cid))
        assert raw is not None and raw["_replan_count"] == 2

    def test_an_extracted_internal_key_is_dropped_not_stored(self):
        llm = MockLLM2Interface(extraction_data={"mood": "ok", "_planted": "x"})
        api = API.from_definition(_fsm(), llm_interface=llm)
        cid, _ = api.start_conversation()

        records = _warnings(lambda: api.converse("hi", cid))

        assert _internal_warnings(records) == []
        raw = api.fsm_manager.copy_raw_context_data(api.get_sub_conversation_id(cid))
        assert raw is not None and "_planted" not in raw
