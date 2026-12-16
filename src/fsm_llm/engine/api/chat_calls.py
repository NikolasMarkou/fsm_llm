"""The ``call`` states of a definition, inside a chat (plan b437dce8 step 31, epic item 7.1).

The engine runs one step per message: a chat that pushed the frame of a ``call`` state would hand
every later message to the child, one step each, and a finished child would leave the caller's
reply for one message later. ``finish_calls`` is what a chat entry point (``fsm-llm``, the
monitor) calls after ``start_conversation`` and after each ``converse``, so that a frame runs on
the message-free loop and only comes back to the user when it stops for them.
"""

from __future__ import annotations

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import RunBudgetExceededError
from fsm_llm.logging import logger

from .conversation import API

__all__ = ["finish_calls"]

#: Steps one frame may take before the chat gives the turn back to the user.
MAX_CHAT_FRAME_STEPS = 50
#: Frames one message may run through (a call state leading to another call state).
MAX_CHAT_CALLS = 16

_FINAL = frozenset({Status.OK.value, Status.FAILED.value, Status.ABORTED.value})


class _Back(Exception):
    """Raised by the step hook once the frame was popped: the root takes its steps itself."""


def finish_calls(api: API, conversation_id: str, reply: str) -> str:
    """*reply*, followed by what the ``call`` states of the conversation say once they are through.

    Interface contract: a sync call with no turn in flight. While a pushed frame is on top it runs
    on ``run_until_terminal`` until it is popped or stops by itself (it waits for the user, a
    notice or an approver: the last thing it said is kept and the next message is its); a root
    that stands on a ``call`` state with a final record takes the one step that routes on it. A
    conversation with neither gets *reply* back and no model call. A spent step bound is one
    WARNING and ends the drive; any other error of a step propagates.
    """
    keys = {
        state_id: state.call.result_key
        for state_id, state in api.fsm_definition.states.items()
        if state.call is not None
    }
    if not keys:
        return reply
    replies = [reply]

    def in_frame(step: int) -> None:
        if api.get_stack_depth(conversation_id) == 1:
            raise _Back

    for _ in range(MAX_CHAT_CALLS):
        if api.has_conversation_ended(conversation_id):
            break
        if api.get_stack_depth(conversation_id) > 1:
            try:
                steps = api.run_until_terminal(
                    conversation_id,
                    max_steps=MAX_CHAT_FRAME_STEPS,
                    before_step=in_frame,
                )
            except _Back:
                continue
            except RunBudgetExceededError as error:
                logger.warning(
                    f"a call frame did not finish within its {error.budget} budget"
                )
                break
            replies += [s.response for s in steps if s.response][-1:]
            break
        key = keys.get(api.get_current_state(conversation_id))
        record = api.get_data(conversation_id).get(key) if key else None
        if not isinstance(record, dict) or record.get("status") not in _FINAL:
            break
        replies.append(api.advance(conversation_id).response or "")
    return "\n".join(said for said in replies if said)
