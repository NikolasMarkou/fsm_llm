"""The overwrite decision of the additive bulk pass: ``_bulk_verdict`` as a pure function."""

from fsm_llm.engine.kinds.conversation.extraction import _bulk_verdict


def _verdict(
    value,
    current,
    message="make it green",
    *,
    agent=False,
    configured=True,
    digest=None,
):
    return _bulk_verdict(
        value,
        current,
        user_message=message,
        agent_managed=agent,
        configured=configured,
        recorded_digest=digest,
    )


class TestUngrounded:
    def test_an_empty_message(self):
        assert _verdict("green", "red", "") == "skip"
