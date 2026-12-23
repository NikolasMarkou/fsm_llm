"""What the builder routes accept and say for a design session.

Pure functions, no route and no state: ``parse_command`` turns a command name and its
arguments into one call on a ``DesignSession`` and ``design_body`` builds the fields of a
reply. The routes do the locking, the worker threads and the HTTP statuses. Every text a
reply carries is already plain (defanged, capped) by the design package; the page still
escapes it.

A command the session cannot apply (a ``save`` of an invalid draft, a name the session
does not own) is no error here: the session answers ``reply_kind`` ``refused`` with a
``reason``. ``save`` has no ``overwrite`` argument: only what the session owns is
replaced.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from fsm_llm.meta.design import (
    DesignReply,
    DesignSession,
    LibrarySavePort,
    SaveResult,
)
from fsm_llm.meta.output import format_artifact_json

from ..constants import MAX_LIBRARY_NAME_LENGTH

__all__ = ["COMMANDS", "RelativeSavePort", "design_body", "parse_command"]

COMMANDS = (
    "show",
    "diff",
    "check",
    "undo",
    "redo",
    "goto",
    "fix",
    "try",
    "adopt",
    "save",
    "save_session",
)
_MAX_FIX_NUMBERS = 50

Call = Callable[[DesignSession], DesignReply]


class RelativeSavePort(LibrarySavePort):
    """The library save port of the monitor: the same writes, but the result names the file
    relative to the library (``fsms/pizza.json``), so no reply carries an absolute path.
    ``reserved_ids`` is called at each save (on the worker thread, never at construction on the
    loop) for the ids a file may not take."""

    def __init__(
        self,
        library_dir: str | os.PathLike[str],
        *,
        reserved_ids: Callable[[], Iterable[str]],
        **kwargs: Any,
    ) -> None:
        super().__init__(library_dir, **kwargs)
        self._reserved_ids = reserved_ids

    def save(
        self, kind: str, name: str, document: Any, *, overwrite: bool
    ) -> SaveResult:
        self._reserved = tuple(self._reserved_ids())
        saved = super().save(kind, name, document, overwrite=overwrite)
        base = Path(os.path.expanduser(os.fspath(self._root))).resolve()
        try:
            shown = saved.path.relative_to(base)
        except ValueError:  # not under the library: show the name and the folder only
            shown = Path(saved.path.parent.name) / saved.path.name
        return SaveResult(shown, saved.name, saved.kind, saved.warnings)


def _bad(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def _is_count(value: object) -> bool:
    """A positive integer (a JSON ``true`` is not one)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _only(command: str, args: Mapping[str, Any], names: tuple[str, ...]) -> None:
    extra = sorted(k for k in args if k not in names)
    if extra:
        allowed = ", ".join(names) if names else "none"
        raise _bad(
            f"the {command} command does not take {extra[0][:40]!r} "
            f"(its arguments: {allowed})"
        )


def _count_arg(command: str, args: Mapping[str, Any], name: str) -> int | None:
    value = args.get(name)
    if value is None:
        return None
    if not _is_count(value):
        raise _bad(f"{command} {name} must be a version number (a positive integer)")
    return int(value)


def _parse_diff(args: Mapping[str, Any]) -> Call:
    _only("diff", args, ("a", "b"))
    a, b = _count_arg("diff", args, "a"), _count_arg("diff", args, "b")
    return lambda session: session.diff(a, b)


def _parse_goto(args: Mapping[str, Any]) -> Call:
    _only("goto", args, ("number",))
    number = _count_arg("goto", args, "number")
    if number is None:
        raise _bad("goto needs a version number")
    return lambda session: session.goto(number)


def _parse_fix(args: Mapping[str, Any]) -> Call:
    _only("fix", args, ("numbers", "all", "run"))
    given = [k for k in ("numbers", "all", "run") if args.get(k) not in (None, False)]
    if len(given) != 1:
        raise _bad(
            "fix takes exactly one of numbers (a list), all (true) or run (true)"
        )
    if given[0] == "all":
        if args["all"] is not True:
            raise _bad("fix all must be true")
        return lambda session: session.fix(all=True)
    if given[0] == "run":
        if args["run"] is not True:
            raise _bad("fix run must be true")
        return lambda session: session.fix_run()
    numbers = args["numbers"]
    if (
        not isinstance(numbers, list)
        or not numbers
        or len(numbers) > _MAX_FIX_NUMBERS
        or not all(_is_count(n) for n in numbers)
    ):
        raise _bad(
            f"fix numbers must be a list of 1 to {_MAX_FIX_NUMBERS} suggestion numbers "
            "(positive integers)"
        )
    chosen = [int(n) for n in numbers]
    return lambda session: session.fix(chosen)


def _parse_try(args: Mapping[str, Any]) -> Call:
    _only("try", args, ("messages", "inputs"))
    messages = args.get("messages")
    inputs = args.get("inputs")
    if messages is not None and not (
        isinstance(messages, list) and all(isinstance(m, str) for m in messages)
    ):
        raise _bad("try messages must be a list of texts")
    if inputs is not None and not (
        isinstance(inputs, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in inputs.items())
    ):
        raise _bad("try inputs must be an object of texts")
    sent = list(messages or ())
    given = dict(inputs) if inputs else None
    return lambda session: session.try_run(sent, given)


def _parse_adopt(args: Mapping[str, Any]) -> Call:
    _only("adopt", args, ("document",))
    document = args.get("document")
    if not isinstance(document, dict):
        raise _bad("adopt needs a document (a JSON object)")
    return lambda session: session.adopt_document(document)


def _name_arg(command: str, args: Mapping[str, Any]) -> str | None:
    """The optional ``name`` argument of a save."""
    name = args.get("name")
    if name is not None and not (
        isinstance(name, str) and 0 < len(name) <= MAX_LIBRARY_NAME_LENGTH
    ):
        raise _bad(
            f"{command} name must be a text of 1 to {MAX_LIBRARY_NAME_LENGTH} characters"
        )
    return name


def _parse_save(args: Mapping[str, Any]) -> Call:
    _only("save", args, ("name", "allow_invalid"))
    name = _name_arg("save", args)
    allow = args.get("allow_invalid", False)
    if not isinstance(allow, bool):
        raise _bad("save allow_invalid must be true or false")
    return lambda session: session.save(name, allow_invalid=allow)


def _parse_save_session(args: Mapping[str, Any]) -> Call:
    _only("save_session", args, ("name",))
    name = _name_arg("save_session", args)
    return lambda session: session.save_session(name)


# the commands that take arguments, and the calls of those that take none
_PARSERS: dict[str, Callable[[Mapping[str, Any]], Call]] = {
    "diff": _parse_diff,
    "goto": _parse_goto,
    "fix": _parse_fix,
    "try": _parse_try,
    "adopt": _parse_adopt,
    "save": _parse_save,
    "save_session": _parse_save_session,
}
_PLAIN_CALLS: dict[str, Call] = {
    "show": lambda session: session.show(),
    "check": lambda session: session.check(),
    "undo": lambda session: session.undo(),
    "redo": lambda session: session.redo(),
}


def parse_command(command: str, args: Mapping[str, Any]) -> Call:
    """The call a command and its arguments make on a session.

    ``HTTPException`` 400 with a plain ``detail`` for an unknown command, an unknown or
    missing argument or a wrong type. It never reads the session, so a bad request is
    refused before any slot is taken.
    """
    if command not in COMMANDS:
        shown = command[:40] if isinstance(command, str) else ""
        raise _bad(f"unknown command {shown!r}; the commands are {', '.join(COMMANDS)}")
    if parser := _PARSERS.get(command):
        return parser(args)
    _only(command, args, ())
    return _PLAIN_CALLS[command]


def _result_fields(session: DesignSession, design: Mapping[str, Any]) -> dict[str, Any]:
    """The result fields of a builder reply, read from the current version of ``session``."""
    current = session.current
    if current is None:
        return {}
    check = design.get("check") or {}
    return {
        "artifact": current.artifact,
        "artifact_json": format_artifact_json(current.artifact),
        "artifact_type": current.kind,
        "is_valid": current.is_valid,
        "runnable": current.is_valid,  # always is_valid, kept for the wire
        "validation_errors": [f["message"] for f in check.get("errors", ())],
        "validation_warnings": [f["message"] for f in check.get("warnings", ())],
        "repair_rounds_used": 0,
    }


def design_body(
    session: DesignSession,
    reply: DesignReply | None,
    internal_state: dict[str, Any],
) -> dict[str, Any]:
    """The fields of a builder reply of a design session.

    ``design`` is the reply's own snapshot, else a fresh one. ``reply`` and ``response``
    are the same text (``response`` is the field older clients read). The result fields
    come from the CURRENT version, never from the agent: an edit through the op lane or
    an undo does not move the agent's own result.
    """
    design = reply.design if reply is not None else session.snapshot().as_dict()
    body: dict[str, Any] = {
        "is_complete": session.is_complete(),
        "internal_state": internal_state,
        "design": design,
    }
    if reply is not None:
        body["reply"] = reply.text
        body["response"] = reply.text
        body["reply_kind"] = reply.kind.value
        if reply.reason:
            body["reason"] = reply.reason
    body.update(_result_fields(session, design))
    return body
