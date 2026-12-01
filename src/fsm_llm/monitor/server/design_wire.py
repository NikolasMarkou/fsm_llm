"""What the builder routes say and accept for a design session (plan 030aea07, step 14).

Pure functions, no route and no state: the request side (``parse_command``: a command name and its
arguments, checked by name and type, into one call on a ``DesignSession``) and the reply side
(``design_body``: the fields a builder reply carries when its session is a design session). The
routes of ``routes_builder`` and ``routes_fsm`` do the locking, the worker threads and the HTTP
statuses; this module only decides what is acceptable and how it is worded. Every text a reply
carries is already plain (defanged, capped) by the design package; the page still escapes it.

Interface contract
------------------
``COMMANDS``
  the commands ``POST /api/builder/command`` runs: ``show``, ``diff``, ``check``, ``undo``, ``redo``,
  ``goto``, ``fix``, ``try``, ``adopt``, ``suggest_more``, ``apply_idea``, ``ask``, ``save`` and ``save_session``.
``parse_command(command, args) -> Callable[[DesignSession], DesignReply]``
  checks the command name and each argument (name, type, range) and returns the call to run on a
  session. Raises ``HTTPException`` 400 with a plain ``detail`` for an unknown command, an
  unknown or missing argument or a wrong type; it never reads the session, so a bad request is
  refused before any slot is taken. ``show``, ``check``, ``undo`` and ``redo`` take no arguments;
  ``diff`` takes ``a`` and ``b`` (positive integers, both optional); ``goto`` takes ``number``;
  ``fix`` takes exactly one of ``numbers`` (a list of positive integers), ``all`` (true) or ``run``
  (true: the last failed test run); ``try`` takes ``messages`` (a list of texts) and ``inputs`` (a
  mapping of texts to texts), both optional (their size limits are the run port's, a report of
  status ``refused``), or ``auto`` (true) with an optional ``count`` (a whole number from 1 to
  ``AUTO_MAX``): the model writes that many user scripts and each is played on an FSM draft, one
  report with a ``scripts`` array and a summary computed by code (``count`` without ``auto``, ``auto``
  with messages or inputs and a bad ``count`` are a 400 naming the cap; a workflow or agent draft is
  a refused reply); ``adopt`` takes ``document`` (a JSON object); ``suggest_more`` takes none (one
  model call: ideas the model had beyond the checker's list, in ``design.ideas``, labelled its opinion);
  ``apply_idea`` takes ``number`` (a positive integer, an idea of ``design.ideas``: one change request);
  ``save`` takes ``name`` (a text of at most ``MAX_LIBRARY_NAME_LENGTH`` characters, optional: the name
  this session saved under, else the loaded name) and ``allow_invalid`` (a boolean, default false): the
  current draft is written to the library through ``DesignSession.save``, which owns the rules the
  page needs (D-048): a draft with check errors is refused unless ``allow_invalid`` is true (a 200 with
  ``reply_kind`` ``refused`` and ``reason`` ``invalid``: the page asks "save anyway" and sends it again
  with ``allow_invalid``), a name this session does not own is refused (``reason`` ``exists``) and so is
  an owned one somebody else changed since it was loaded or saved (``reason`` ``changed``). There is no
  ``overwrite`` argument: only what the session owns is replaced. No model call. The reply names the
  file relative to the library, never an absolute path.
  ``ask`` takes ``question`` (a text, at most ``ASK_QUESTION_CHARS``: one model call, an answer labelled
  the model's reading, never a change; a missing, empty or oversized question is a 400 naming the cap);
  ``save_session`` takes ``name`` (a text of at most ``MAX_LIBRARY_NAME_LENGTH`` characters, optional: the
  name already kept, else the loaded name; the library judges the name): the session is kept in the
  library's ``design`` folder and every later change is written to it (no model call; a refusal, for no
  library, a name that exists and was not made by this session, is a 200 ``refused``).
``design_body(session, reply, internal_state) -> dict``
  the fields every builder reply of a design session carries: ``is_complete``, ``internal_state``,
  ``design`` (the reply's own snapshot, else a fresh one), and, with a reply, ``reply`` and
  ``response`` (the same text: ``response`` is the field older clients read) and ``reply_kind`` (and
  ``reason`` when the reply has one: ``save`` only, ``invalid``, ``exists``, ``changed``, or ``bound`` for a
  ``fix run`` refused because the try's own time bound ended it); for
  a session that has a draft also the result fields an older client reads (``artifact``,
  ``artifact_json``, ``artifact_type``, ``is_valid``, ``runnable``, ``validation_errors``,
  ``validation_warnings``, ``repair_rounds_used``) from the CURRENT version, never from the agent
  (an edit through the op lane or an undo does not move the agent's own result).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from fsm_llm.agents.meta_design import (
    DesignReply,
    DesignSession,
    LibrarySavePort,
    SaveResult,
)
from fsm_llm.agents.meta_design.ask import ask_refusal
from fsm_llm.agents.meta_design.auto import AUTO_DEFAULT, count_refusal
from fsm_llm.agents.meta_output import format_artifact_json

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
    "suggest_more",
    "apply_idea",
    "ask",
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


def _parse_try_auto(args: Mapping[str, Any]) -> Call:
    if args.get("messages") is not None or args.get("inputs") is not None:
        raise _bad("try auto takes no messages or inputs: the model writes the scripts")
    count = args.get("count")
    if count is None:
        number = AUTO_DEFAULT
    else:
        refusal = count_refusal(count)
        if refusal:
            raise _bad(f"try auto: {refusal}")
        number = int(count)
    return lambda session: session.try_auto(number)


def _parse_try(args: Mapping[str, Any]) -> Call:
    _only("try", args, ("messages", "inputs", "auto", "count"))
    if args.get("auto") not in (None, False):
        if args["auto"] is not True:
            raise _bad("try auto must be true")
        return _parse_try_auto(args)
    if args.get("count") is not None:
        raise _bad("try count is read with auto (true) only")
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


def _parse_apply_idea(args: Mapping[str, Any]) -> Call:
    _only("apply_idea", args, ("number",))
    value = args.get("number")
    if value is None or not _is_count(value):
        raise _bad("apply_idea needs number (an idea number, a positive integer)")
    number = int(value)
    return lambda session: session.apply_idea(number)


def _parse_ask(args: Mapping[str, Any]) -> Call:
    _only("ask", args, ("question",))
    question = args.get("question")
    refusal = ask_refusal(question)
    if refusal:
        raise _bad(f"ask: {refusal}")
    asked = str(question)
    return lambda session: session.ask(asked)


def _parse_save(args: Mapping[str, Any]) -> Call:
    _only("save", args, ("name", "allow_invalid"))
    name = args.get("name")
    if name is not None and not (
        isinstance(name, str) and 0 < len(name) <= MAX_LIBRARY_NAME_LENGTH
    ):
        raise _bad(
            f"save name must be a text of 1 to {MAX_LIBRARY_NAME_LENGTH} characters"
        )
    allow = args.get("allow_invalid", False)
    if not isinstance(allow, bool):
        raise _bad("save allow_invalid must be true or false")
    saved_as = name
    return lambda session: session.save(saved_as, allow_invalid=allow)


def _parse_save_session(args: Mapping[str, Any]) -> Call:
    _only("save_session", args, ("name",))
    name = args.get("name")
    if name is not None and not (
        isinstance(name, str) and 0 < len(name) <= MAX_LIBRARY_NAME_LENGTH
    ):
        raise _bad(
            f"save_session name must be a text of 1 to {MAX_LIBRARY_NAME_LENGTH} characters"
        )
    kept = name
    return lambda session: session.save_session(kept)


def parse_command(command: str, args: Mapping[str, Any]) -> Call:
    """The call a command and its arguments make on a session; see the module contract."""
    if command not in COMMANDS:
        shown = command[:40] if isinstance(command, str) else ""
        raise _bad(f"unknown command {shown!r}; the commands are {', '.join(COMMANDS)}")
    if command == "diff":
        return _parse_diff(args)
    if command == "goto":
        return _parse_goto(args)
    if command == "fix":
        return _parse_fix(args)
    if command == "try":
        return _parse_try(args)
    if command == "adopt":
        return _parse_adopt(args)
    if command == "apply_idea":
        return _parse_apply_idea(args)
    if command == "ask":
        return _parse_ask(args)
    if command == "save":
        return _parse_save(args)
    if command == "save_session":
        return _parse_save_session(args)
    _only(command, args, ())
    plain_calls: dict[str, Call] = {
        "show": lambda session: session.show(),
        "check": lambda session: session.check(),
        "undo": lambda session: session.undo(),
        "redo": lambda session: session.redo(),
        "suggest_more": lambda session: session.suggest_more(),
    }
    return plain_calls[command]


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
    """The fields of a builder reply of a design session; see the module contract."""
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
