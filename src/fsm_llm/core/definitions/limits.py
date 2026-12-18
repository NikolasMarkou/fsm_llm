"""Identifier charset policy and the size caps the definition models share."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# The default result keys of the `call`, `parallel` and `wait` kinds (the key a state's record
# is written to when its config names none) are spelled with the kinds, in the leaf the kind
# registry is built from; re-exported here for the config models.
from fsm_llm.core.kind_call import (
    DEFAULT_CALL_RESULT_KEY as DEFAULT_CALL_RESULT_KEY,
)
from fsm_llm.core.kind_call import (
    DEFAULT_PARALLEL_RESULT_KEY as DEFAULT_PARALLEL_RESULT_KEY,
)
from fsm_llm.core.kind_call import (
    DEFAULT_WAIT_RESULT_KEY as DEFAULT_WAIT_RESULT_KEY,
)

# The single source of truth for every identifier-shaped field in this module:
# `State.id`, `Transition.target_state`, `TransitionOption.target_state` and
# `IntentDefinition.name` (`FSMDefinition.initial_state` has only `min_length`; it
# is bound by `initial_state in states`). ASCII-only, letter-or-underscore first. Two spellings
# because pydantic's `Field(pattern=)` wants the source string while
# `IntentDefinition.validate_name_format` needs a compiled object -- see the
# D-025 anchor there for why that field must NOT migrate to `pattern=`.
ASCII_IDENTIFIER_PATTERN = r"^[a-zA-Z_][a-zA-Z0-9_]*$"
_ASCII_IDENTIFIER = re.compile(ASCII_IDENTIFIER_PATTERN)

# Cap of the free text a model returns in a response model (``message``,
# ``reasoning``). ``llm/parsing.py`` truncates a recovered raw reply to it, so it must
# build the same capped model the pydantic field declares: one definition here.
RESPONSE_TEXT_MAX_LENGTH = 5000

#: Largest ``priority`` a transition or condition may carry (lower wins).
MAX_PRIORITY = 1000

#: Most intents a classification schema holds, the fallback included. The
#: ``intents`` field cap and the validator's tie warning (a tie of more
#: distinct targets than ``MAX_CLASSIFICATION_INTENTS - 1`` cannot be
#: classified) both read it; lives here, not in ``constants.py`` (pinned).
MAX_CLASSIFICATION_INTENTS = 15

#: Longest ``Conversation.summary`` (and ``ContextCompactor`` summary), in
#: characters; lives here, not in ``constants.py`` (pinned).
CONVERSATION_SUMMARY_MAX_CHARS = 2000

#: ``SynthesizeConfig`` default result key and caps (goal text, key names);
#: here, not in ``constants.py`` (pinned).
DEFAULT_SYNTHESIS_RESULT_KEY = "synthesis_result"
#: The ``origin`` of the states a ``synthesize`` form is expanded into.
SYNTHESIZE_ORIGIN = "synthesize"
#: The lifetime turn budget of the frame that runs the procedure of a synthesize state.
DEFAULT_SYNTHESIZE_MAX_STEPS = 40
SYNTHESIZE_GOAL_MAX_LENGTH = 2000
SYNTHESIZE_KEY_MAX_LENGTH = 100

#: The ``retry`` derived form (gospel 2.6): the default attempt bound and the ``origin`` of the
#: states it is expanded into.
DEFAULT_RETRY_MAX_ATTEMPTS = 3
RETRY_ORIGIN = "retry"

#: ``ParallelStateConfig`` default and hard cap of ``max_concurrency``, and the most branches
#: one ``parallel`` state runs (a ``map`` over a model-extracted list is otherwise an unbounded
#: number of tool runs); here, not in ``constants.py`` (pinned).
DEFAULT_PARALLEL_CONCURRENCY = 4
PARALLEL_MAX_CONCURRENCY = 32
PARALLEL_MAX_BRANCHES = 64

#: The name under which the ``inputs`` expressions of a ``parallel`` ``map`` read the current item.
PARALLEL_ITEM_NAME = "item"

#: The one parameter the ``aggregate`` tool of a ``parallel`` state receives: the list of branch entries.
PARALLEL_AGGREGATE_PARAMETER = "entries"

#: The longest notice name (an ASCII identifier) a ``wait`` state waits for; here, not in
#: ``constants.py`` (pinned).
WAIT_NOTICE_MAX_LENGTH = 64
#: The most notices one ``wait`` state may list in ``notices``.
WAIT_MAX_NOTICES = 16
#: The longest ``timeout_seconds`` of a ``wait`` state: 30 days (a wall-clock deadline, so a
#: wait that must outlast that is a loop of waits).
WAIT_MAX_TIMEOUT_SECONDS = 30 * 24 * 3600.0

#: The notice a finished spawned run owes its spawner. The ``Runner`` sends it, a ``wait`` state
#: joins it and the team rules of ``check_fsm`` read it.
NOTICE_CALL_DONE = "call_done"

#: The caps of a ``call`` state that ``spawn``s its target as a run of its own (plan b437dce8 step 11):
#: the most notices its ``inbox`` pre-loads into the child, the most characters of compact JSON one
#: payload of them may hold, and the deepest nesting of that data; here, not in ``constants.py``
#: (pinned), like the other form caps.
SPAWN_MAX_INBOX = 8
SPAWN_INBOX_PAYLOAD_MAX_CHARS = 10_000
SPAWN_INBOX_PAYLOAD_MAX_DEPTH = 8

#: The bounds of a ``call`` state that evaluates a graph VALUE (``call.eval``, plan b437dce8 step
#: 21): how deep evaluated graphs may nest (a root's eval frame is depth 1), what one value may
#: hold before it is read at all (characters of its texts and keys, nodes, nesting), the turn
#: budget of an evaluated frame whose call sets no ``max_steps``, and the size of the cache of
#: judged digests; here, not in ``constants.py`` (pinned), like the other form caps.
MAX_EVAL_DEPTH = 3
EVAL_GRAPH_MAX_CHARS = 200_000
EVAL_GRAPH_MAX_NODES = 20_000
EVAL_GRAPH_MAX_DEPTH = 64
DEFAULT_EVAL_MAX_STEPS = 100
EVAL_VERDICT_CACHE_SIZE = 256

#: The caps of the arrival fields of a state (schema 5.0): most keys one ``set`` or ``clear``
#: holds, longest ``say`` text (the cap of ``response_instructions``) and longest ``origin``;
#: here, not in ``constants.py`` (pinned), like the synthesis and call ones.
ARRIVAL_MAX_KEYS = 64
STATE_TEXT_MAX_LENGTH = 5000
STATE_ORIGIN_MAX_LENGTH = 200

#: The id of an executable, as the envelope spells it and as a ``call`` target names one: the
#: one spelling (the envelope model and the call models both read it).
EXECUTABLE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:/-]*$"
EXECUTABLE_ID_MAX_LENGTH = 128

#: The caps of the executable envelope models (``executable`` and ``executable_pattern`` read
#: them): most entries in a list of names, longest single name.
EXECUTABLE_MAX_ITEMS = 256
EXECUTABLE_NAME_MAX_LENGTH = 128


def nests_deeper_than(
    value: Any, limit: int, sequences: tuple[type[Any], ...] = (Sequence,)
) -> bool:
    """True when a container of `value` sits deeper than `limit` (the root is 1).

    A container is any ``Mapping`` or any of ``sequences`` that is not text or bytes (by
    default every ``Sequence``, a tuple too), so a caller's ``MappingProxyType`` or tuple cannot slip under the bound.
    Iterative (an explicit stack): a recursive walk would hit the very limit it guards
    against.
    """
    stack = [(value, 1)]
    while stack:
        node, level = stack.pop()
        children: Iterable[Any]
        if isinstance(node, Mapping):
            children = node.values()
        elif isinstance(node, sequences) and not isinstance(
            node, (str, bytes, bytearray)
        ):
            children = node
        else:
            continue
        if level > limit:
            return True
        stack.extend((child, level + 1) for child in children)
    return False
