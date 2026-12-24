"""The grader of the reference tasks of the retired synthesis bench."""

from tests.test_fsm_llm_synthesis.reference_tasks import (
    holds,
)


class TestTheGrader:
    def test_a_gold_inside_a_list_of_labels_fails(self):
        banned = frozenset({"billing", "technical", "sales", "other"})
        assert holds("billing", "Billing", banned)
        assert not holds("billing", "billing, technical", banned)
