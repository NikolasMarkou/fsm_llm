"""Constants of the tool layer: context keys, defaults, message templates, the tool
statuses and the text of one stored tool observation (``OBSERVATION_ENTRY``).

The agents classes of the same names (``fsm_llm.agents.constants``) assign every
attribute below from these classes. At run time the classes that share a name are
linked (``MirroredConstants``, ``mirror``): setting or deleting a shared name on any of
them sets or deletes it on all of them.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Iterable
from typing import Any

# A shared constant is mirrored on the classes that hold it under one module lock: no subclassing, no properties, no registry as a class attribute, no per-group lock.
_LOCK = threading.RLock()
_MIRRORS: dict[tuple[type, str], tuple[type, ...]] = {}
# A copying class links the names the lower class body declared, recorded at class creation; never read them from `vars(owner)` when the link is made.
_DECLARED: weakref.WeakKeyDictionary[type, tuple[str, ...]] = (
    weakref.WeakKeyDictionary()
)


class MirroredConstants(type):
    """Metaclass of a constants class that shares attributes with another class.

    A class made with it behaves as a plain class; only assignment and deletion
    of a name registered with :func:`mirror` also assign or delete that name on
    the other classes of the group. The write to a peer goes through
    ``type.__setattr__``, which bypasses this hook, so no write loops.

    ``class C(metaclass=MirroredConstants, mirrors=(Lower, ...))`` links, once *C*
    exists, every name the body of each *Lower* declared.

    The write to the class and to its peers happens under one module lock, so
    the last writer wins on every class of the group (a reader takes no lock).
    """

    def __new__(
        mcs,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        *,
        mirrors: tuple[type, ...] = (),
        **kwargs: Any,
    ) -> MirroredConstants:
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)
        _DECLARED[cls] = tuple(key for key in namespace if key.isupper())
        for owner in mirrors:
            mirror(owner, cls, _DECLARED[owner])
        return cls

    def __setattr__(cls, name: str, value: Any) -> None:
        with _LOCK:
            super().__setattr__(name, value)
            for peer in _MIRRORS.get((cls, name), ()):
                type.__setattr__(peer, name, value)

    def __delattr__(cls, name: str) -> None:
        with _LOCK:
            super().__delattr__(name)
            for peer in _MIRRORS.get((cls, name), ()):
                if name in vars(peer):
                    type.__delattr__(peer, name)


def mirror(owner: type, copy: type, names: Iterable[str]) -> None:
    """Link attribute *names* of *copy* to the same names of *owner*.

    Both classes must use :class:`MirroredConstants` (``TypeError`` otherwise) and
    hold the very same object under each name when called (``ValueError``
    otherwise: a copy that already drifted is a defect, not a link). The link is
    symmetric and joins groups: a name that *owner* already shares with a third
    class is shared by all three.
    """
    for cls in (owner, copy):
        if not isinstance(cls, MirroredConstants):
            raise TypeError(f"{cls.__qualname__} must use MirroredConstants")
    pending = tuple(names)
    with _LOCK:
        for name in pending:
            if name not in vars(owner) or vars(owner)[name] is not vars(copy).get(name):
                raise ValueError(
                    f"{copy.__qualname__}.{name} is not the object "
                    f"{owner.__qualname__}.{name}"
                )
        for name in pending:
            group = dict.fromkeys(
                [
                    owner,
                    copy,
                    *_MIRRORS.get((owner, name), ()),
                    *_MIRRORS.get((copy, name), ()),
                ]
            )
            for member in group:
                _MIRRORS[(member, name)] = tuple(c for c in group if c is not member)


def mirror_links() -> dict[tuple[type, str], tuple[type, ...]]:
    """A copy of the registry: ``(class, name)`` to the other classes sharing the name."""
    with _LOCK:
        return dict(_MIRRORS)


class ContextKeys(metaclass=MirroredConstants):
    """The context keys a tool call is read from and the sentinel for no tool."""

    # Tool selection (extracted by LLM in think state)
    TOOL_NAME = "tool_name"
    TOOL_INPUT = "tool_input"

    # Sentinel value for "no tool selected"
    NO_TOOL = "none"


class Defaults(metaclass=MirroredConstants):
    """Default configuration values of the tool layer."""

    # Largest integer an agent limit (``max_*``/``num_*``) or an artifact int
    # config field may take: 63 bits. A larger int is no real limit, and past
    # 4300 digits it breaks every f-string, log line and ``json.dumps`` of it.
    MAX_INT_LIMIT = 2**63 - 1
    MAX_OBSERVATION_LENGTH = 2000
    # Largest per-call tool ``timeout_seconds``: the most a thread wait accepts
    # (``threading.TIMEOUT_MAX``; a larger wait raises OverflowError).
    MAX_TOOL_TIMEOUT_S = threading.TIMEOUT_MAX
    # Tool-selection classification threshold (``to_classification_schema``).
    TOOL_CONFIDENCE_THRESHOLD = 0.4


class ErrorMessages(metaclass=MirroredConstants):
    """Error messages of the tool layer."""

    TOOL_NOT_FOUND = "Tool '{name}' not found in registry"
    TOOL_EXECUTION_FAILED = "Tool '{name}' execution failed: {error}"
    TOOL_NOT_LOGGED = (
        "Tool '{name}' was not run: the event log could not record the call"
    )
    TOOL_TIMED_OUT = (
        "Tool '{name}' timed out after {timeout} s; its outcome is unknown: it "
        "may still be running and its side effects may still happen. Do not "
        "assume it did not run"
    )
    TOOL_BAD_TIMEOUT = (
        "Tool '{name}' has an invalid timeout_seconds {timeout}: it must be a "
        "finite number above 0 and at most {limit} s; the tool was not run"
    )


class LogMessages(metaclass=MirroredConstants):
    """Log message templates of the tool layer."""

    TOOL_LATE_RESULT = (
        "Tool '{name}' finished after its {timeout} s timeout; "
        "its {outcome} was discarded"
    )


# One tool observation as the agent loop stores it (``agents.recording`` formats
# it with ``OBSERVATION_ENTRY.format``; ``agents.untrusted_reply`` measures the
# wrapper with it). Defined here so the tool layer owns its own wire text.
OBSERVATION_ENTRY = "[Step {step}] Tool: {tool} | Input: {input} | Result: {result}"


class ToolObservationPrefix:
    """Prefixes that tell the model how a tool call ended (``ToolResult.observation``)."""

    # The call ran and failed (or never ran: unknown tool, bad arguments).
    FAILED = "[TOOL FAILED]"
    # The call timed out: it may still be running, its effects may happen.
    OUTCOME_UNKNOWN = "[TOOL OUTCOME UNKNOWN]"


class ToolRunStatus:
    """How a call that was sent to a tool ended (``ToolResult.status``).

    Written to ``ContextKeys.TOOL_STATUS`` by the executors that run a tool;
    the other statuses there (``skipped``, ``rejected``,
    ``awaiting_approval``) mean no tool ran.
    """

    SUCCESS = "success"
    FAILED = "failed"
    # The call timed out: it may still be running and may still take effect.
    # Distinct from FAILED so no reader treats it as "safe to run again".
    UNKNOWN = "unknown"
    # The three values below mean NO tool ran for the turn.
    SKIPPED = "skipped"
    REJECTED = "rejected"
    AWAITING_APPROVAL = "awaiting_approval"
    # Statuses that mean a tool really ran.
    RAN = frozenset({SUCCESS, FAILED, UNKNOWN})
