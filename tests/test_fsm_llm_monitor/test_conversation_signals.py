"""Plan 51fde95b step 12.3a: classification results and the cut-off flag on the conversation snapshot."""

from __future__ import annotations

from fsm_llm import API
from fsm_llm.testing import ScriptedLLM
from fsm_llm_monitor.instance_manager.snapshots import snapshot_from_api

_FSM = {
    "name": "T",
    "description": "d",
    "initial_state": "a",
    "persona": "p",
    "states": {
        "a": {
            "id": "a",
            "description": "a",
            "conversation": {
                "purpose": "p",
            },
            "transitions": [{"target_state": "b", "description": "go", "priority": 1}],
        },
        "b": {
            "id": "b",
            "description": "b",
            "conversation": {
                "purpose": "p",
            },
        },
    },
}


def _started():
    api = API.from_definition(_FSM, llm_interface=ScriptedLLM(default_response="hi"))
    conversation_id, _ = api.start_conversation()
    return api, conversation_id, api.fsm_manager.instances[conversation_id].context


class TestClassificationAndCutOff:
    def test_a_turn_with_nothing_to_show_has_none(self):
        api, cid, _ = _started()
        snap = snapshot_from_api(api, cid)
        assert snap is not None
        assert (snap.classification_results, snap.cut_off) == (None, None)
        assert snap.transition_classification is None
