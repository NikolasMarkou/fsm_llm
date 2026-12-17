"""The ``fsm-llm`` chat REPL (``--mode run``)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .cli_support import escape_unencodable_output, load_env_file
from .constants import (
    CLI_EXIT_FAILURE,
    CLI_EXIT_INTERRUPTED,
    CLI_EXIT_OK,
    DEFAULT_TEMPERATURE,
    ENV_FSM_PATH,
    ENV_LLM_MAX_TOKENS,
    ENV_LLM_TEMPERATURE,
)
from .context.filtering import redacting_json_default
from .core.definitions import FSMError, MissingExecutorError
from .core.fsm_library import LibraryError
from .core.redaction import redact_context
from .engine.api.chat_calls import finish_calls
from .engine.api.conversation import API
from .llm import DEFAULT_MAX_TOKENS, resolve_model
from .logging import logger, setup_file_logging
from .text import capped_line

if TYPE_CHECKING:
    from .engine.executables import ExecutableRegistry

# --------------------------------------------------------------


def _report_failure(e: Exception) -> int:
    """Log *e*, print ``Error: <e>`` on stderr and return the failure exit code.

    Interface contract: the one failure report of the REPL, shared by a definition
    or setting that is refused at startup, the first model call
    (``start_conversation``) and every later turn. Returns
    ``CLI_EXIT_FAILURE`` (1, as every failure path of the CLIs; never a negative
    code, which a shell reads as 255). Never raises for a message the terminal
    cannot encode (``escape_unencodable_output`` ran).
    """
    logger.exception(e)
    message = capped_line(" ".join(str(e).split()), 1000)
    print(f"Error: {message}", file=sys.stderr)
    return CLI_EXIT_FAILURE


def _targets(executables: str | None, library: str | None) -> ExecutableRegistry | None:
    """The registry the ``call`` states of the chat resolve in, or ``None`` when none was given.

    Interface contract: with ``--executables DIR`` or ``--library DIR`` it is the built-ins plus
    the documents of DIR and of ``<library>/executables`` (what ``fsm-llm-run`` builds). A missing
    ``--executables`` directory is ``FileNotFoundError``, a symlinked library folder
    ``LibraryError``. Imported here: a chat with no ``call`` state loads none of it.
    """
    if executables is None and library is None:
        return None
    from .engine.executables.directory import with_directories
    from .meta.builders.executables import default_registry

    return with_directories(
        default_registry(),
        [Path(executables)] if executables is not None else [],
        Path(library) if library is not None else None,
        prog="fsm-llm",
    )


_RUN_INSTEAD = {
    "call": "a call hands the conversation to the child, so your next messages would "
    "drive it; run a strategy or an agent with fsm-llm-run (a synthesize state, which loads "
    "as call states, runs from Python with fsm_llm.synthesis.SynthesisRegistry or in "
    "fsm-llm-monitor --library)",
}


def _refusal(e: MissingExecutorError) -> str:
    """The one line for a state ``fsm-llm`` cannot run: kind, id, why, what to run.

    A refusal that names a role (``details["role"]``, raised by ``API`` for a role that needs a
    ``RoleCatalog``) says so instead: the role, the state, what it names, and that this CLI
    has no role catalog. A persona-only role is never refused."""
    role = (e.details or {}).get("role")
    if role is not None:
        needs, name = e.details.get("needs", "a name"), e.details.get("name", "?")
        where = f" (state '{e.state_id}')" if e.state_id else ""
        return (
            f"this FSM has role '{role}'{where} that names {needs} "
            f"'{name}', and fsm-llm has no role catalog: run it from Python with "
            "API(roles=RoleCatalog(...))"
        )
    why = _RUN_INSTEAD.get(e.kind or "", "it has no executor here")
    return f"this FSM has a '{e.kind}' state ('{e.state_id}') that fsm-llm cannot run: {why}"


def _settings(
    model: str, max_history_size: int, max_message_length: int
) -> dict[str, Any]:
    """The keyword settings of the chat's ``API``: the model, the env values, the two limits.

    Raises ``ValueError`` for a temperature or max-tokens variable that is no number.
    """
    try:
        temperature = float(os.environ.get(ENV_LLM_TEMPERATURE, DEFAULT_TEMPERATURE))
        max_tokens = int(os.environ.get(ENV_LLM_MAX_TOKENS, DEFAULT_MAX_TOKENS))
    except ValueError as e:
        raise ValueError(
            f"Invalid environment variable value for temperature or max_tokens: {e}"
        ) from e
    logger.info(
        json.dumps(
            {
                "llm_model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            indent=3,
        )
    )
    return {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_history_size": max_history_size,
        "max_message_length": max_message_length,
    }


def _open_api(
    fsm_path: str,
    settings: dict[str, Any],
    executables: str | None,
    library: str | None,
) -> API:
    """The ``API`` of the definition at *fsm_path*.

    A definition with a ``call`` state gets the registry of *executables* and *library*.
    Raises what ``API.from_file`` and ``_targets`` raise; ``MissingExecutorError`` is a
    definition this CLI cannot run.
    """
    logger.info(f"Loading FSM from file: {fsm_path}")
    logger.info(f"Starting FSM conversation with model: {settings['model']}")
    logger.info(
        f"Conversation history parameters: "
        f"max_history_size={settings['max_history_size']}, "
        f"max_message_length={settings['max_message_length']}"
    )
    try:
        return API.from_file(fsm_path, **settings)
    except MissingExecutorError as e:
        # DECISION plan-2026-11-28T175224-276ef57a/D-034
        # `fsm-llm` registers no executor, and no target resolver unless the user named where
        # the targets are: without one, say so in one line, with what to run instead. Do NOT
        # wire `targets=` without `finish_calls` (`_chat`, `_turns`: a frame left to `converse`
        # alone takes the chat over: one step of a strategy per message).
        targets = _targets(executables, library) if e.kind == "call" else None
        if targets is None:
            raise
    return API.from_file(fsm_path, targets=targets, **settings)


def _say(response: str) -> None:
    """Show one reply. A silent state replies "": no empty ``System:`` line is printed."""
    if response:
        logger.info(f"System: {response}")
        print(f"System: {response}")


def _turns(fsm: API, conversation_id: str) -> int | None:
    """Read and answer messages until the conversation ends or the user leaves.

    Returns ``None`` then, and the exit code of a turn that failed or was interrupted.
    """
    while not fsm.has_conversation_ended(conversation_id):
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            logger.info("Input stream closed or interrupted")
            break

        if user_input.lower() == "exit":
            logger.info("User requested exit")
            break

        try:
            response = fsm.converse(
                user_message=user_input, conversation_id=conversation_id
            )
            _say(finish_calls(fsm, conversation_id, response))

            # DECISION plan-2026-09-20T114608-a8e47b88/D-014
            # `default=redacting_json_default`, NEVER `default=str`: a
            # handler-stored non-JSON-native value (datetime, set, ...)
            # must not crash the CLI's debug/dump path, and `str(obj)`
            # falls back to `repr(obj)`, which would write a secret field
            # of a custom object (`Creds(api_key='sk-...')`) verbatim into
            # `logs/`. The shared hook returns only the type name.
            # Lazy (D-016): no redaction or dump runs unless DEBUG is on.
            logger.opt(lazy=True).debug(
                "Context data: {}",
                lambda: json.dumps(
                    redact_context(fsm.get_data(conversation_id)),
                    default=redacting_json_default,
                ),
            )
        except KeyboardInterrupt:
            # C8: Ctrl-C mid-turn ends the session cleanly (the caller still
            # ends the conversation) instead of a traceback.
            logger.info("Interrupted during a turn")
            return CLI_EXIT_INTERRUPTED
        except Exception as e:
            return _report_failure(e)
    return None


def _chat(fsm: API) -> int:
    """Hold one conversation with *fsm* on the terminal and return the exit code."""
    # DECISION plan-2026-11-05T134105-5ed71cf2/D-018
    # The terminal gets the CLI's product (reply, hint, data dump, failure)
    # through print(), NOT the logger: setup_file_logging() swaps loguru's
    # default sink for one that skips fsm_llm records (93d78536/D-011) and
    # every record of this module is an fsm_llm record. Do NOT "fix" this by
    # adding a console sink (it fights D-011's host-record dedup) or by
    # touching replace_default_handler. The logger calls stay for the file log.
    # A reply the terminal cannot encode (lone surrogate, cp1252/ascii stdout)
    # is written as \uXXXX through the shared cli_support helper; do NOT add a
    # second escape routine here, and do NOT let a print end the session.
    escape_unencodable_output()
    print("Type 'exit' to end the conversation.")

    # A failure of this first model call is reported like a failure of any later
    # turn (``Error: ...``, exit 1), not as a raw traceback; Ctrl-C still
    # propagates to ``__main__`` (exit 130). No conversation exists yet, so there
    # is nothing to end.
    try:
        conversation_id, response = fsm.start_conversation()
        response = finish_calls(fsm, conversation_id, response)
    except Exception as e:
        return _report_failure(e)

    try:
        _say(response)
        code = _turns(fsm, conversation_id)
        if code is not None:
            return code
        dump = json.dumps(
            redact_context(fsm.get_data(conversation_id)),
            indent=3,
            default=redacting_json_default,
        )
        logger.info("Data: \n{}", dump)
        print(f"Data: \n{dump}")
    finally:
        fsm.end_conversation(conversation_id)
        logger.info("Conversation ended")
    return CLI_EXIT_OK


def main(
    fsm_path,
    max_history_size,
    max_message_length,
    *,
    model=None,
    env_file=None,
    executables=None,
    library=None,
):
    """
    Run an interactive FSM conversation from the CLI.

    Uses the public API class (not FSMManager directly) for consistency
    with how extension packages integrate.

    Interface contract: *model* is the ``--model`` flag (``None``: use env
    ``LLM_MODEL``); *env_file* is the ``--env-file`` path (``None``: read no
    file). *executables* and *library* are the ``--executables`` and ``--library``
    directories: with either, a definition with a ``call`` state runs (``_targets``);
    with neither it is refused in one line. The model is *model*, then the process environment (which an
    *env_file* fills only where the process has no value; a blank value
    counts as none), else
    ``ModelNotConfiguredError``. Raises ``FileNotFoundError`` for a missing,
    unreadable or non-UTF-8 *env_file*. Returns the exit code.
    """

    # DECISION plan-2026-11-12T073150-d454fd62/D-005
    # A .env file is read only when the caller asks (--env-file), through the
    # one loader ``fsm_llm.env.load_env``; the process environment still wins.
    # Do NOT search for a .env here and do NOT call python-dotenv directly: a
    # stale file silently supplied the model and keys before this change.
    if env_file is not None:
        load_env_file(env_file)

    # Enable logging for CLI usage (the library disables it by default): file
    # logging enables the library loggers itself.
    setup_file_logging()

    # DECISION plan-2026-11-12T073150-d454fd62/D-005
    # No model is a configuration failure with the one shared message (it names
    # the ways to set one), reported by ``__main__`` as one stderr line. Do NOT
    # fall back to a built-in model here.
    llm_model = resolve_model(model)

    # The one error boundary of startup: a setting or a definition that is refused.
    try:
        settings = _settings(llm_model, max_history_size, max_message_length)
        path = fsm_path or os.getenv(ENV_FSM_PATH)
        if not path:
            raise RuntimeError(
                "No FSM file specified. Use --fsm <path> or set FSM_PATH environment variable."
            )
        fsm = _open_api(path, settings, executables, library)
    except MissingExecutorError as e:
        print(f"Error: {_refusal(e)}", file=sys.stderr)
        return CLI_EXIT_FAILURE
    except LibraryError as e:
        print(f"Error: {e}", file=sys.stderr)
        return CLI_EXIT_FAILURE
    except FileNotFoundError:
        raise  # `__main__` reports a missing file
    except (FSMError, ValueError, OSError) as e:
        return _report_failure(e)

    logger.info(f"Starting conversation with FSM: {path}")
    logger.info("Type 'exit' to end the conversation.")
    return _chat(fsm)


# --------------------------------------------------------------
