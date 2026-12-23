"""
Assertions for conversations and run results, and a path recorder over the event log.

Each function says what a test expects of a driven conversation in one line and
fails with the first divergence in the message. ``source`` is a
``ConversationRun`` (from ``ScriptedUser.run`` or ``advance_until_terminal``) or
an ``(api, conversation_id)`` pair.

The functions raise ``AssertionError`` explicitly, never through an ``assert``
statement, so ``python -O`` does not turn them into no-ops, and set
``__tracebackhide__`` so pytest shows the failing line of the test. They do not
import pytest: every message is built by hand.

Expected codes pass through ``fsm_llm.core.codes`` (``from_string``), so a typo
raises ``ValueError`` listing the vocabulary instead of failing a comparison
that could never pass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from fsm_llm.core.codes import CompletionKind, Reason, Status
from fsm_llm.core.definitions import AdvanceResult, CompletionResponse, FSMError
from fsm_llm.engine.api.conversation import API
from fsm_llm.runtime import EventLog

from .user import ConversationRun

_MAX_SHOWN = 200  # characters of one value or path in a failure message


class _Unset:
    """The type of ``_UNSET``: "this expectation was not given" (``None`` is a value)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<unset>"


#: Default of ``assert_result(reason=)``: not checked. ``reason=None`` means
#: "expects no reason", which is a different claim, so ``None`` cannot be the default.
_UNSET = _Unset()


def _short(text: str) -> str:
    """``text`` cut to ``_MAX_SHOWN`` characters, so one huge value cannot flood a report."""
    if len(text) <= _MAX_SHOWN:
        return text
    return text[: _MAX_SHOWN - 3] + "..."


def _shown(value: object) -> str:
    return _short(repr(value))


def _conversation_of(source: object, who: str) -> tuple[API, str]:
    """The ``(api, conversation_id)`` a ``source`` names; ``TypeError`` for anything else."""
    if isinstance(source, ConversationRun):
        return source.api, source.conversation_id
    if (
        isinstance(source, tuple)
        and len(source) == 2
        and isinstance(source[0], API)
        and isinstance(source[1], str)
    ):
        return source[0], source[1]
    raise TypeError(
        f"{who} reads a ConversationRun or an (api, conversation_id) pair, "
        f"got {type(source).__name__}"
    )


def _read_live(who: str, source: object, what: str) -> Any:
    """Read ``what`` ("state" or "data") of the conversation ``source`` names.

    A conversation the API cannot read (never started on this API, or dropped
    from its ended-conversation cache) fails the assertion with one clear line.
    """
    __tracebackhide__ = True
    api, conversation_id = _conversation_of(source, who)
    try:
        if what == "state":
            return api.get_current_state(conversation_id)
        return api.get_data(conversation_id)
    except (ValueError, FSMError) as error:
        raise AssertionError(
            f"{who}: cannot read the {what} of conversation {conversation_id!r}: "
            f"{error}. The API answers a conversation closed with end_conversation "
            f"from the snapshot taken at the close, and has none for a conversation "
            f"it never started or whose snapshot it dropped; "
            f"ConversationRun.states and .final_state keep the recorded path"
        ) from error


def assert_state(source: ConversationRun | tuple[API, str], /, state_id: str) -> None:
    """Assert the conversation is in state ``state_id`` right now.

    Interface contract:
        - ``source``: a ``ConversationRun`` or an ``(api, conversation_id)``
          pair. The state is read live from the API, so it is the state at the
          moment of the call, not the end of the run. With a pushed FSM it is
          the state of the top of the stack.
        - A conversation closed with ``end_conversation`` is read from the
          API's snapshot taken at the close; one the API cannot read fails the
          assertion with a line saying so.
        - Raises ``AssertionError`` (``state: expected 'x', got 'y'``, with the
          recorded path of a ``ConversationRun``); ``TypeError`` for a bad
          ``source`` or a non-string ``state_id``.
    """
    __tracebackhide__ = True
    if not isinstance(state_id, str):
        raise TypeError(f"state_id is a string, got {type(state_id).__name__}")
    actual = _read_live("assert_state", source, "state")
    if actual != state_id:
        message = f"state: expected {state_id!r}, got {actual!r}"
        if isinstance(source, ConversationRun):
            message += f" (recorded path: {_short(' -> '.join(source.states))})"
        raise AssertionError(message)


def assert_context(
    source: ConversationRun | tuple[API, str], /, **expected: Any
) -> None:
    """Assert named context keys hold the given values; other keys are ignored.

    Interface contract:
        - ``source``: as for ``assert_state``; the data is ``api.get_data(...)``
          read live, so internal keys are not visible and cannot be asserted.
        - ``expected``: key names and values, compared with ``==``. A subset
          check: to demand the exact key set, compare ``api.get_data(...)``
          with a dict yourself.
        - Checks the keys in the order given and reports the first divergence
          (a missing key, or ``context['x']: expected 1, got 2``).
        - ``ValueError`` when no key is named (it would assert nothing);
          ``TypeError`` for a bad ``source``.
    """
    __tracebackhide__ = True
    if not expected:
        raise ValueError("assert_context needs at least one key=value to check")
    data = _read_live("assert_context", source, "data")
    for key, wanted in expected.items():
        if key not in data:
            raise AssertionError(
                f"context: key {key!r} is missing (keys: {sorted(data)})"
            )
        actual = data[key]
        if actual != wanted:
            raise AssertionError(
                f"context[{key!r}]: expected {_shown(wanted)}, got {_shown(actual)}"
            )


def _path_of(source: object) -> tuple[str, ...]:
    """The visited path a ``source`` holds: a run, state ids, or ``AdvanceResult`` steps."""
    if isinstance(source, ConversationRun):
        return source.states
    if isinstance(source, (str, bytes)) or not isinstance(source, Sequence):
        raise TypeError(
            "assert_path reads a ConversationRun, a sequence of state ids or a "
            f"sequence of AdvanceResult, got {type(source).__name__}"
        )
    items = tuple(source)
    if all(isinstance(item, str) for item in items):
        return items  # also the empty path
    if all(isinstance(item, AdvanceResult) for item in items):
        steps: tuple[AdvanceResult, ...] = items
        return (steps[0].state_before, *(step.state_after for step in steps))
    raise TypeError(
        "assert_path: a sequence holds state ids (str) or AdvanceResult, not a mix "
        "or anything else"
    )


def _arrow(path: Sequence[str]) -> str:
    return _short(" -> ".join(path)) if path else "(empty)"


def assert_path(
    source: ConversationRun | Sequence[str] | Sequence[AdvanceResult],
    expected: Sequence[str],
    /,
    *,
    exact: bool = True,
) -> None:
    """Assert the states a conversation visited, in order.

    Interface contract:
        - ``source``: a ``ConversationRun`` (its ``states``; a stay repeats the
          id), a sequence of state ids (``PathRecorder.path(...)``, which has
          no repeat for a stay), or a non-empty sequence of ``AdvanceResult``
          (the first ``state_before`` then every ``state_after``).
        - ``expected``: a sequence of state ids (not one string).
        - ``exact=True`` (default): the path must equal ``expected``. The
          failure names the first index where they differ and prints both
          paths.
        - ``exact=False``: ``expected`` must be an ordered subsequence of the
          path (other states and repeats may lie between); the failure names
          the first expected state not found.
        - ``TypeError`` for a bad ``source`` or ``expected``.
    """
    __tracebackhide__ = True
    if isinstance(expected, (str, bytes)) or not isinstance(expected, Sequence):
        raise TypeError(
            f"expected is a sequence of state ids, got {type(expected).__name__}"
        )
    wanted = tuple(expected)
    for item in wanted:
        if not isinstance(item, str):
            raise TypeError(f"a state id is a string, got {type(item).__name__}")
    actual = _path_of(source)
    both = f"\n  expected: {_arrow(wanted)}\n  actual:   {_arrow(actual)}"
    if not exact:
        position = 0
        for number, state in enumerate(wanted):
            try:
                position = actual.index(state, position) + 1
            except ValueError:
                after = (
                    f"after {actual[position - 1]!r} (index {position - 1})"
                    if position
                    else "in the path"
                )
                raise AssertionError(
                    f"path: expected state {state!r} (item {number} of the expected "
                    f"path) was not visited {after}{both}"
                ) from None
        return
    if actual == wanted:
        return
    for index, (want, got) in enumerate(zip(wanted, actual, strict=False)):
        if want != got:
            raise AssertionError(
                f"path: first difference at index {index}: expected {want!r}, "
                f"got {got!r}{both}"
            )
    if len(actual) < len(wanted):
        stopped = f"after {actual[-1]!r}" if actual else "before the first state"
        raise AssertionError(
            f"path: stopped {stopped} (index {len(actual) - 1}), expected "
            f"{wanted[len(actual)]!r} next{both}"
        )
    if not wanted:
        raise AssertionError(
            f"path: expected an empty path, but it started at {actual[0]!r}{both}"
        )
    raise AssertionError(
        f"path: expected it to end at {wanted[-1]!r} (index {len(wanted) - 1}), "
        f"but it went on to {actual[len(wanted)]!r}{both}"
    )


def _normalised(
    kind: CompletionKind | str | None,
    status: Status | str | None,
    reason: Reason | str | None | _Unset,
) -> tuple[str | None, str | None, str | None | _Unset]:
    """Expected values as wire strings; a typo raises ``ValueError`` listing the vocabulary."""
    return (
        None if kind is None else CompletionKind.from_string(kind).value,
        None if status is None else Status.from_string(status).value,
        reason
        if reason is _UNSET or reason is None
        else Reason.from_string(reason).value,  # type: ignore[arg-type]
    )


def _field_of(result: object, name: str) -> tuple[bool, object]:
    """``(present, value)`` of ``name`` in a result mapping or ``CompletionResponse``."""
    if isinstance(result, Mapping):
        return (name in result, result.get(name))
    if isinstance(result, CompletionResponse):
        if name == "kind":
            return True, result.kind
        return False, None
    raise TypeError(
        "assert_result reads a result mapping ({kind, text, calls} of a completion "
        "state or {status, procedure_id, version, reason} of a synthesis state) or a "
        f"CompletionResponse, got {type(result).__name__}"
    )


def assert_result(
    result: Mapping[str, Any] | CompletionResponse | None,
    *,
    kind: CompletionKind | str | None = None,
    status: Status | str | None = None,
    reason: Reason | str | None | _Unset = _UNSET,
) -> None:
    """Assert the ``kind``, ``status`` and ``reason`` of a run result.

    Interface contract:
        - ``result``: the value a state wrote to its result key (an llm state's
          ``{kind, text, calls}``, a record with ``status`` and ``reason``), or
          a ``CompletionResponse`` (``kind`` only).
        - ``kind``, ``status``: a member of ``CompletionKind`` or ``Status`` or
          its string; ``None`` (default) does not check it.
        - ``reason``: a ``Reason`` member or string; ``None`` asserts the result
          carries NO reason (the key is ``None`` or absent); left out, it is
          not checked.
        - Every expected value is validated first: a typo raises ``ValueError``
          listing the vocabulary. Naming nothing to check is a ``ValueError``
          too.
        - Checks ``kind``, then ``status``, then ``reason``, and reports the
          first divergence. A result that is ``None`` (the key was never
          written) or lacks the checked field fails with its own message.
        - ``TypeError`` for a result that is neither a mapping nor a
          ``CompletionResponse``.
    """
    __tracebackhide__ = True
    want_kind, want_status, want_reason = _normalised(kind, status, reason)
    if want_kind is None and want_status is None and want_reason is _UNSET:
        raise ValueError("assert_result needs at least one of kind, status or reason")
    if result is None:
        raise AssertionError(
            "result: expected a result mapping, got None (was the result key written?)"
        )
    checks: tuple[tuple[str, Any, tuple[str, ...]], ...] = (
        ("kind", want_kind, tuple(member.value for member in CompletionKind)),
        ("status", want_status, tuple(member.value for member in Status)),
        ("reason", want_reason, tuple(member.value for member in Reason)),
    )
    for name, wanted, vocabulary in checks:
        if wanted is _UNSET or (wanted is None and name != "reason"):
            continue
        present, actual = _field_of(result, name)
        if not present and wanted is None:
            continue  # "no reason" holds when the result carries none
        if not present:
            holder = (
                "a CompletionResponse has no " + name
                if isinstance(result, CompletionResponse)
                else f"the result has no {name!r} (keys: {sorted(result)})"
            )
            raise AssertionError(f"{name}: expected {wanted!r}, but {holder}")
        shown = getattr(actual, "value", actual)  # a member shows as its value
        if shown == wanted:
            continue
        note = (
            ""
            if shown is None or shown in vocabulary
            else f" (not in the {name} vocabulary {list(vocabulary)})"
        )
        raise AssertionError(f"{name}: expected {wanted!r}, got {shown!r}{note}")


class PathRecorder:
    """Reads the states each conversation visited from an event log.

    Give its log to the ``API`` that code under test drives (an agent, a runner)
    when no ``ConversationRun`` exists to ask for the path::

        recorder = PathRecorder()
        api = API.from_definition(fsm, llm_interface=llm, event_log=recorder.event_log)
        ...                                   # code under test talks to api
        assert_path(recorder.path(conversation_id), ["start", "done"])

    Interface contract:
        - ``event_log``: the ``EventLog`` it reads, its own in memory unless one
          was given (``PathRecorder(log)`` reads a log the host already has). A
          log given to the ``API`` keeps a conversation after it ended.
        - The path of a frame is its initial state (the ``start`` record, or the
          state a pushed frame began in) and the target of every executed
          transition. A pushed FSM is its own frame with its own id. A stay adds
          nothing (``ConversationRun.states`` repeats the id, the recorder does
          not). A conversation restored from a log records no initial state.
          A hop whose turn was rolled back later stays recorded.
        - ``path(conversation_id)``: ``ValueError`` for an id it never saw.
          ``frames`` is the tuple of conversation ids seen: the trees by the
          time of their first line, the frames of a tree in push order.
        - ``clear()`` forgets what the log holds so far; later lines are read.
        - It only reads: a conversation runs the same with and without it. At
          privacy level ``shape`` a pushed frame has no initial state.
    """

    def __init__(self, event_log: EventLog | None = None) -> None:
        self.event_log = EventLog() if event_log is None else event_log
        self._cleared: dict[str, int] = {}  # root id -> the last seq ``clear`` saw

    def _paths(self) -> dict[str, list[str]]:
        """The path of every frame the log holds past the cleared lines, in ``frames`` order."""
        trees: list[tuple[str, str, dict[str, list[str]]]] = []
        for root in self.event_log.conversation_ids():
            first, ids, cleared = "", [root], self._cleared.get(root, 0)
            paths: dict[str, list[str]] = {}
            for event in self.event_log.read(root):
                kind, frame, state = event.get("type"), event.get("frame"), None
                owner = ids[min(frame, len(ids) - 1)] if frame else root
                if kind == "context/record" and event.get("source") == "start":
                    state = event.get("state")
                elif kind == "stack/push" and isinstance(event.get("depth"), int):
                    del ids[event["depth"] - 1 :]
                    owner = str(event.get("child_conversation_id"))
                    ids.append(owner)
                    ref = event.get("state_ref")
                    if not event.get("restored") and isinstance(ref, str):
                        state = self.event_log.get_json(ref)["current_state"]
                elif kind == "stack/pop" and isinstance(event.get("depth"), int):
                    del ids[max(event["depth"], 1) :]
                elif kind == "transition" and event.get("executed"):
                    state = event.get("to_state")
                if state is not None and event["seq"] > cleared:
                    first = first or str(event.get("ts"))
                    paths.setdefault(owner, []).append(str(state))
            if paths:
                trees.append((first, root, paths))
        return {
            cid: path for _, _, paths in sorted(trees) for cid, path in paths.items()
        }

    def path(self, conversation_id: str) -> tuple[str, ...]:
        """The states recorded for ``conversation_id``; ``ValueError`` if it was never seen."""
        paths = self._paths()
        if conversation_id not in paths:
            raise ValueError(
                f"no path recorded for conversation {conversation_id!r}; "
                f"recorded: {list(paths)}"
            )
        return tuple(paths[conversation_id])

    @property
    def frames(self) -> tuple[str, ...]:
        """The conversation ids recorded so far, in the order first seen."""
        return tuple(self._paths())

    def clear(self) -> None:
        """Forget every path recorded so far."""
        for root in self.event_log.conversation_ids():
            for event in self.event_log.read(root):
                self._cleared[root] = event["seq"]
