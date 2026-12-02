"""
The slash-command chat loop of a design session (plan 030aea07, step 12): ``run_chat``.

``fsm-llm-meta --chat`` and ``--edit NAME`` are this loop over a ``DesignSession``. It owns no
state of the draft and no rule of the session: a line that starts with ``/`` is a command that calls
one method of the session, any other line is ``session.send(line)`` (a collect turn before the first
build, one change after it, D-004 of plan 030aea07). Input and output are injected callables, so the
loop runs and is tested without a terminal. Output is plain text: no colour, no cursor control, and
every character the model or a document could smuggle in (an escape sequence) is stripped before it
is written.

Interface contract
------------------
``run_chat(session, *, read, write, notice=None, opening="", library=None, model=None,
overwrite=False, show_working=False, clock=time.monotonic) -> int``
  ``session`` is a ``DesignSession`` the CALLER has opened: ``session.start()`` for a new draft or
  ``session.load(name)`` for a saved one (their reply text is ``opening``, printed after the banner;
  the loop itself never starts or loads, so a refused load can end the process before any prompt).
  ``read(prompt) -> str`` returns one line without its newline and raises ``EOFError`` at the end of
  the input; ``write(text)`` writes ``text`` and a newline to the normal channel; ``notice(text)`` the
  same to the error channel (default: ``write``) for the errors, the interrupt notice and the
  unsaved-draft notice. ``library`` and ``model`` are labels for the banner; ``overwrite`` is the
  ``--overwrite`` of the command line (``/save NAME`` may replace a name this session did not
  create); ``show_working`` prints one line before a command that calls a model and, on ``notice``,
  one line each time the stage of that call changes (``  ... Repairing the draft (round 1 of 2), 34 s
  in``; the fixed words of ``progress.line``, never model text); the CLI sets it when stdin is a
  terminal, so a scripted or piped transcript is never touched (D-031). ``clock`` times
  them (a call of one second or more is followed by ``(took N s)``).
  Returns the exit code: 0 after ``/quit`` or the end of the input, 130 after ``KeyboardInterrupt``
  (the notice ``Interrupted.`` is printed first). Nothing else leaves the loop: an error a command
  raises (``FSMError``, ``LibraryError``, ``OSError``, ``ValueError``, and as the last line of
  defence any ``Exception``) is one plain defanged line on ``notice`` and the next prompt follows.
  At the exit, a draft that differs from the last one saved or loaded prints
  ``Unsaved draft (version N): use /save NAME`` on ``notice`` (with ``(the design session 'x' is kept:
  --resume reopens it)`` after it when the session is kept, step 22); the loop never prompts for it.
  The loop writes no file: the only path to the library is ``session.save``.
``COMMANDS``
  the ``(name, usage, summary)`` rows ``/help`` prints, in order.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from fsm_llm.core.definitions import FSMError
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.text import strip_unsafe_text

from .auto import AUTO_DEFAULT
from .checks import plain
from .progress import line as stage_words
from .reply import DesignReply, ReplyKind
from .session import DesignSession
from .session_surface import canon

__all__ = ["COMMANDS", "PROMPT", "run_chat"]

PROMPT = "> "
EXIT_INTERRUPTED = 130
_ERROR_CHARS = 300
_NAME_CHARS = 64
_SLOW_SECONDS = 1.0
_WORKING = "Working on it (a model call can take a minute)..."

COMMANDS: tuple[tuple[str, str, str], ...] = (
    ("help", "/help", "this list"),
    ("show", "/show", "draw the draft"),
    ("diff", "/diff [A B]", "what changed (default: the version before this one)"),
    ("check", "/check", "the checker's findings"),
    (
        "suggest",
        "/suggest [more]",
        "numbered suggestions from the findings; more asks the model for ideas of its own "
        "(its opinion, one model call)",
    ),
    ("apply", "/apply N", "make idea N of /suggest more one change request"),
    (
        "ask",
        "/ask QUESTION",
        "ask the model about the draft (its reading, never a change, one model call)",
    ),
    ("fix", "/fix N [N...] | all", "have the builder fix those suggestions"),
    ("undo", "/undo", "back to the previous version"),
    ("redo", "/redo", "forward to the next version"),
    ("goto", "/goto N", "jump to version N"),
    ("versions", "/versions", "list the versions"),
    (
        "try",
        "/try MSG | MSG ...",
        "run the draft (an FSM: your messages; a workflow or agent: KEY=VALUE | KEY=VALUE)",
    ),
    (
        "try",
        "/try auto [N]",
        "an FSM against N model-written user scripts, default 3, at most 5 "
        "(N+1 model sessions, a few minutes)",
    ),
    ("fixrun", "/fixrun", "fix what the last /try showed"),
    ("load", "/load NAME [KIND]", "open a saved fsm, workflow or agent"),
    ("list", "/list", "what the library holds"),
    ("save", "/save [NAME]", "save the draft (a draft with errors is refused)"),
    ("save!", "/save! [NAME]", "save the draft even with errors"),
    (
        "save-session",
        "/save-session [NAME]",
        "keep this design session in the library (versions, undo, redo): every change is "
        "kept from now on; --resume NAME or /resume NAME reopens it (/save writes the artifact)",
    ),
    ("sessions", "/sessions", "the design sessions kept in the library"),
    ("resume", "/resume NAME", "reopen a kept design session (replaces this draft)"),
    ("quit", "/quit", "leave (also Ctrl-D)"),
)
_KINDS = ("fsm", "workflow", "agent")


def _is_number(words: list[str]) -> bool:
    """Whether ``words`` is exactly one whole number (``/try auto 2``)."""
    return len(words) == 1 and words[0].isascii() and words[0].isdigit()


class _Chat:
    """The state of one loop: the injected channels and the version last saved."""

    def __init__(
        self,
        session: DesignSession,
        read: Callable[[str], str],
        write: Callable[[str], None],
        notice: Callable[[str], None] | None,
        library: str | None,
        overwrite: bool,
        show_working: bool,
        clock: Callable[[], float],
    ) -> None:
        self.session = session
        self.read = read
        self.out = write
        self.err = notice if notice is not None else write
        self.library = library
        self.overwrite = overwrite
        self.show_working = show_working
        self.clock = clock
        current = session.current
        # a loaded document is on disk as it is; any other draft is unsaved until /save
        self.listed: tuple[object, ...] | None = None  # the suggestions last printed
        self.saved = (
            canon(current.artifact)
            if current is not None and current.source == "load"
            else None
        )
        self.handlers: dict[str, Callable[[str], object]] = {
            "help": self.do_help,
            "show": lambda arg: self.say(session.show()),
            "diff": self.do_diff,
            "check": lambda arg: self.say(session.check()),
            "suggest": self.do_suggest,
            "apply": self.do_apply,
            "ask": self.do_ask,
            "fix": self.do_fix,
            "undo": lambda arg: self.say(session.undo()),
            "redo": lambda arg: self.say(session.redo()),
            "goto": self.do_goto,
            "versions": lambda arg: self.say(session.versions()),
            "try": self.do_try,
            "fixrun": self.do_fixrun,
            "load": self.do_load,
            "list": self.do_list,
            "save": lambda arg: self.do_save(arg, force=False),
            "save!": lambda arg: self.do_save(arg, force=True),
            "save-session": self.do_save_session,
            "sessions": self.do_sessions,
            "resume": self.do_resume,
        }

    # ------------------------------------------------------------------ output

    def write(self, text: str) -> None:
        self.out(strip_unsafe_text(text, multiline=True))

    def error(self, text: str) -> None:
        self.err(strip_unsafe_text(text, multiline=True))

    def say(self, reply: DesignReply) -> DesignReply:
        self.write(reply.text)
        return reply

    def slow(self, call: Callable[[], DesignReply]) -> DesignReply:
        """``call()`` printed, with the elapsed time after a call that took a while."""
        # DECISION plan-2026-11-30T235344-030aea07/D-031
        # Stage lines go to the error channel ONLY when ``show_working`` is on (the CLI sets it when
        # stdin is a terminal): a piped or scripted transcript, a test and ``--request`` mode stay
        # byte for byte what they were, with no flag to forget. The seconds in a line come from the
        # session's own clock, never from ``self.clock`` (a scripted clock counts its reads). Do NOT
        # print stage lines for a pipe "so a log shows them", do NOT write them to stdout (it is the
        # transcript) and do NOT add a second stage printer to ``meta_cli``.
        stop = None
        if self.show_working:
            self.error(_WORKING)
            stop = self.session.progress.listen(self.stage_line)
        began = self.clock()
        try:
            reply = self.say(call())
        finally:
            if stop is not None:
                stop()
        took = self.clock() - began
        if took >= _SLOW_SECONDS:
            self.write(f"(took {took:.0f} s)")
        return reply

    def stage_line(self, stage: str, detail: str) -> None:
        """One line on the error channel when the stage of the call in flight changes: the fixed
        words of ``progress.line`` and the seconds the call has run (the session's own clock, never
        this loop's, so a scripted ``clock`` sees no extra read)."""
        now = self.session.progress.current()
        seconds = f", {now['seconds']:.0f} s in" if now else ""
        self.error(f"  ... {stage_words(stage, detail)}{seconds}")

    # ------------------------------------------------------------------ the loop

    def run(self, banner: list[str], opening: str) -> int:
        for line in banner:
            self.write(line)
        if opening:
            self.write("")
            self.write(opening)
        code = 0
        try:
            while self.step():
                pass
        except KeyboardInterrupt:
            self.error("Interrupted.")
            code = EXIT_INTERRUPTED
        self.unsaved_notice()
        return code

    def step(self) -> bool:
        """One prompt; ``False`` when the chat is over."""
        try:
            line = self.read(PROMPT)
        except EOFError:
            self.write("")
            return False
        line = line.strip()
        if not line:
            return True
        try:
            if line.startswith("/"):
                return self.command(line[1:])
            reply = self.slow(lambda: self.session.send(line))
            if reply.kind in (ReplyKind.BUILD, ReplyKind.EDIT):
                self.suggest_after()
        except (FSMError, LibraryError, OSError, ValueError) as e:
            self.error(f"Error: {plain(str(e), _ERROR_CHARS)}")
        except Exception as e:  # the last line of defence: a bug never ends a chat
            self.error(
                f"Unexpected error ({type(e).__name__}): {plain(str(e), _ERROR_CHARS)}"
            )
        return True

    def command(self, text: str) -> bool:
        name, _, arg = text.strip().partition(" ")
        name = name.lower()
        if name == "quit":
            return False
        handler = self.handlers.get(name)
        if handler is None:
            shown = plain(name, 30) or "(none)"
            names = ", ".join(dict.fromkeys(row[1].split(" ")[0] for row in COMMANDS))
            self.error(f"Unknown command /{shown}. The commands are {names}.")
            return True
        handler(arg.strip())
        return True

    def suggest_after(self) -> None:
        """The numbered suggestions after a new version (no model call), when there are any."""
        current = self.session.current
        if current is None:
            return
        listed = self.session.suggestions()
        rows = listed.design.get("suggestions") or []
        shown = tuple((r.get("severity"), r.get("title"), r.get("where")) for r in rows)
        if not rows:
            self.listed = None
        elif shown == self.listed:
            self.write("")
            self.write("The suggestions are the same as before (/suggest lists them).")
        else:
            self.listed = shown
            self.write("")
            self.write(listed.text)

    def unsaved_notice(self) -> None:
        current = self.session.current
        if current is not None and canon(current.artifact) != self.saved:
            kept = self.session.session_name
            tail = (
                f" (the design session {plain(kept, _NAME_CHARS)!r} is kept: "
                "--resume reopens it)"
                if kept
                else ""
            )
            self.error(
                f"Unsaved draft (version {current.number}): use /save NAME{tail}"
            )

    # ------------------------------------------------------------------ commands

    def do_help(self, arg: str) -> None:
        self.write(
            "Say in plain words what to build or change. A line that starts with / "
            "is a command:"
        )
        width = max(len(row[1]) for row in COMMANDS)
        for _, usage, summary in COMMANDS:
            self.write(f"  {usage.ljust(width)}  {summary}")

    def numbers(self, words: list[str], usage: str) -> list[int] | None:
        """``words`` as integers; ``None`` (and the usage line) when one is not."""
        try:
            return [int(w) for w in words]
        except ValueError:
            self.error(f"Usage: {usage}")
            return None

    def do_diff(self, arg: str) -> None:
        words = arg.split()
        found = self.numbers(words, "/diff [A B]") if len(words) <= 2 else None
        if found is None:
            if len(words) > 2:
                self.error("Usage: /diff [A B]")
            return
        if len(found) == 2:
            self.say(self.session.diff(found[0], found[1]))
        elif found:
            self.say(self.session.diff(None, found[0]))
        else:
            self.say(self.session.diff())

    def do_suggest(self, arg: str) -> None:
        words = arg.lower().split()
        if not words:
            self.say(self.session.suggestions())
        elif words == ["more"]:
            self.slow(self.session.suggest_more)
        else:
            self.error("Usage: /suggest [more]")

    def do_apply(self, arg: str) -> None:
        words = arg.split()
        found = self.numbers(words, "/apply N") if len(words) == 1 else None
        if found is None:
            if len(words) != 1:
                self.error("Usage: /apply N")
            return
        self.slow(lambda: self.session.apply_idea(found[0]))

    def do_ask(self, arg: str) -> None:
        if not arg:
            self.error("Usage: /ask QUESTION")
            return
        self.slow(lambda: self.session.ask(arg))

    def do_fix(self, arg: str) -> None:
        words = arg.lower().split()
        if words == ["all"]:
            self.slow(lambda: self.session.fix(all=True))
            return
        found = self.numbers(words, "/fix N [N...] | all") if words else None
        if not found:
            if not words:
                self.error("Usage: /fix N [N...] | all")
            return
        self.slow(lambda: self.session.fix(found))

    def do_goto(self, arg: str) -> None:
        words = arg.split()
        found = self.numbers(words, "/goto N") if len(words) == 1 else None
        if found is None:
            if len(words) != 1:
                self.error("Usage: /goto N")
            return
        self.say(self.session.goto(found[0]))

    def do_try(self, arg: str) -> None:
        words = arg.split()
        if words and words[0] == "auto" and "|" not in arg:
            if len(words) == 1 or _is_number(words[1:]):
                number = int(words[1]) if len(words) == 2 else AUTO_DEFAULT
                self.slow(lambda: self.session.try_auto(number))
            else:  # not played as the typed message "auto five" (L11); `auto | next` is typed
                self.error("Usage: /try auto [N]")
            return
        parts = [p.strip() for p in arg.split("|") if p.strip()]
        current = self.session.current
        if current is None or current.kind == "fsm":
            self.slow(lambda: self.session.try_run(parts))
            return
        inputs: dict[str, str] = {}
        for part in parts:
            key, sep, value = part.partition("=")
            if not sep or not key.strip():
                self.error(
                    f"Usage: /try KEY=VALUE | KEY=VALUE (not {plain(part, 60)!r})"
                )
                return
            inputs[key.strip()] = value.strip()
        self.slow(lambda: self.session.try_run(inputs=inputs))

    def do_fixrun(self, arg: str) -> None:
        self.slow(self.session.fix_run)

    def do_load(self, arg: str) -> None:
        words = arg.split()
        if not words or len(words) > 2:
            self.error("Usage: /load NAME [fsm|workflow|agent]")
            return
        kind = words[1].lower() if len(words) == 2 else None
        reply = self.say(self.session.load(words[0], kind))
        current = self.session.current
        if reply.kind is ReplyKind.COMMAND and current is not None:
            self.saved = canon(current.artifact)
            self.listed = None

    def do_list(self, arg: str) -> None:
        if self.library is None:
            self.write("There is no library: start the chat with --library DIR.")
            return
        entries = self.session.library_entries()
        if not entries:
            self.write("The library holds no FSM, workflow or agent yet.")
            return
        self.write(f"{len(entries)} in the library:")
        width = max(len(plain(e["name"], _NAME_CHARS)) for e in entries)
        for entry in entries:
            valid = "valid" if entry["valid"] else "not valid"
            how = "editable" if entry["editable"] else "read-only"
            name = plain(entry["name"], _NAME_CHARS).ljust(width)
            self.write(f"  {name}  {entry['kind']:<8}  {valid:<9}  {how}")

    def do_save(self, arg: str, *, force: bool) -> None:
        words = arg.split()
        if len(words) > 1:
            self.error(f"Usage: /save{'!' if force else ''} [NAME]")
            return
        reply = self.say(
            self.session.save(
                words[0] if words else None,
                allow_invalid=force,
                overwrite=self.overwrite,
            )
        )
        current = self.session.current
        if reply.kind is ReplyKind.COMMAND and current is not None:
            self.saved = canon(current.artifact)

    def do_save_session(self, arg: str) -> None:
        words = arg.split()
        if len(words) > 1:
            self.error("Usage: /save-session [NAME]")
            return
        self.say(
            self.session.save_session(
                words[0] if words else None, overwrite=self.overwrite
            )
        )

    def do_sessions(self, arg: str) -> None:
        if self.library is None:
            self.write("There is no library: start the chat with --library DIR.")
            return
        rows = self.session.saved_sessions()
        if not rows:
            self.write("No design session is kept in the library yet (/save-session).")
            return
        self.write(f"{len(rows)} kept in the library:")
        width = max(len(plain(r["name"], _NAME_CHARS)) for r in rows)
        for row in rows:
            name = plain(row["name"], _NAME_CHARS).ljust(width)
            self.write(
                f"  {name}  {row['kind']:<8}  {row['versions']:>2} versions  {row['saved_at']}"
            )

    def do_resume(self, arg: str) -> None:
        words = arg.split()
        if len(words) != 1:
            self.error("Usage: /resume NAME")
            return
        reply = self.say(self.session.resume(words[0]))
        current = self.session.current
        if reply.kind is ReplyKind.COMMAND and current is not None:
            self.listed = None
            self.saved = canon(current.artifact) if current.source == "load" else None


def _banner(
    session: DesignSession, library: str | None, model: str | None
) -> list[str]:
    snapshot = session.snapshot()
    label = plain(model or snapshot.model_label, 80)
    where = (
        f"library {plain(library, 120)}"
        if library
        else "no library (/save, /load and /list need --library DIR)"
    )
    lines = [f"Design chat: model {label}, {where}.", "Type /help for the commands."]
    if snapshot.banner:
        lines.append(snapshot.banner)
    return lines


def run_chat(
    session: DesignSession,
    *,
    read: Callable[[str], str],
    write: Callable[[str], None],
    notice: Callable[[str], None] | None = None,
    opening: str = "",
    library: str | None = None,
    model: str | None = None,
    overwrite: bool = False,
    show_working: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Run the slash-command loop over ``session``; see the module contract."""
    chat = _Chat(session, read, write, notice, library, overwrite, show_working, clock)
    return chat.run(_banner(session, library, model), opening)
