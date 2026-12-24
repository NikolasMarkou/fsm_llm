"""The reference tasks of the retired synthesis bench and their user-turn loop, offline."""

from tests.test_fsm_llm_synthesis.reference_tasks import (
    holds,
)


def _typed(value: str) -> int | str:
    return int(value) if value.isdigit() else value


class TestTheGrader:
    def test_a_gold_inside_a_list_of_labels_fails(self):
        banned = frozenset({"billing", "technical", "sales", "other"})
        assert holds("billing", "Billing", banned)
        assert not holds("billing", "billing, technical", banned)
