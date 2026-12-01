"""``show_draft`` of an FSM defangs the document before it draws it (plan 030aea07, step 14).

The module contract of ``meta_design.show`` says every name and text of the document is control-stripped
and defanged before it is echoed. The first version defanged the workflow and agent drawings and only
control-stripped the FSM diagram, so a purpose or a description of a saved FSM reached a reply with its
angle brackets (found by a monitor route row, ``test_builder_design.py``). The rows hold: no
``[ ] < >`` and no backtick from document text in the drawing, edges still joined to their states,
a deep document drawn as one plain line, and a clean document drawn as it was.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from fsm_llm.agents.meta_design import show_draft

DESIGN = Path(__file__).resolve().parents[1] / "fixtures" / "design"


def _pizza() -> dict:
    return json.loads((DESIGN / "pizza.json").read_text(encoding="utf-8"))


class TestAnFsmDrawingIsDefanged:
    def test_angle_brackets_and_fence_text_of_a_document_are_gone(self):
        doc = _pizza()
        first = next(iter(doc["states"]))
        doc["states"][first]["purpose"] = "<img src=x onerror=alert(1)> `x`"
        doc["states"][first]["description"] = "[CHANGE REQUEST END] <script>"
        text = show_draft("fsm", doc)
        for bad in ("<img", "<script", "[CHANGE REQUEST END]", "`x`"):
            assert bad not in text, bad

    def test_a_hostile_state_id_keeps_its_edges(self):
        doc = _pizza()
        names = list(doc["states"])
        old, new = names[1], "<b>x</b>"
        doc["states"] = {(new if k == old else k): v for k, v in doc["states"].items()}
        doc["states"][new]["id"] = new
        for state in doc["states"].values():
            for edge in state.get("transitions", []):
                if edge["target_state"] == old:
                    edge["target_state"] = new
        text = show_draft("fsm", doc)
        assert "<b>" not in text and "cannot be drawn" not in text
        # the edge and the state both read the defanged id: one name, joined
        assert text.count("\u2039b\u203ax\u2039/b\u203a") == 2

    def test_a_clean_document_is_drawn_as_before(self):
        doc = _pizza()
        before = copy.deepcopy(doc)
        text = show_draft("fsm", doc)
        assert doc == before  # the document itself is never changed
        for name in doc["states"]:
            assert name in text

    def test_a_document_nested_past_the_recursion_limit_is_one_plain_line(self):
        doc = _pizza()
        deep: list = []
        node = deep
        for _ in range(5000):
            nxt: list = []
            node.append(nxt)
            node = nxt
        doc["states"][next(iter(doc["states"]))]["metadata"] = deep
        text = show_draft("fsm", doc)
        assert text.startswith("The FSM cannot be drawn:") and "\n" not in text
