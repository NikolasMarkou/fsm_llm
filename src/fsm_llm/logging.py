"""Library logging: loguru setup, the ``fsm_llm`` disable-by-default rule, CLI sinks."""

from __future__ import annotations

import datetime
import json
import os
import sys
from collections.abc import Callable
from typing import Any

from loguru import logger

from .constants import (
    ENV_LOG_FORMAT,
    ENV_LOG_LEVEL,
    LOG_DEFAULT_COMPRESSION,
    LOG_DEFAULT_CONVERSATION_ID,
    LOG_DEFAULT_FILE_PATTERN,
    LOG_DEFAULT_LEVEL,
    LOG_DEFAULT_RETENTION,
    LOG_DEFAULT_ROTATION,
    LOG_FILE_FORMAT,
    LOG_FORMAT_HUMAN,
    LOG_FORMAT_JSON,
    LOG_HUMAN_FORMAT,
    LOG_HUMAN_FORMAT_WITH_CONTEXT,
    LOG_SINK_FILE,
    LOG_SINK_STDERR,
    LOG_SINK_STDOUT,
)

# --------------------------------------------------------------


def prepare_log_record(record):
    """Filter that gives every log record the standard context fields.

    ``package`` is defaulted only for a library record: the stdout, file and JSON
    sinks also carry host records, which must not be labelled as the library's.
    """
    if "conversation_id" not in record["extra"]:
        record["extra"]["conversation_id"] = LOG_DEFAULT_CONVERSATION_ID
    if "package" not in record["extra"] and _is_library_record(record):
        record["extra"]["package"] = "fsm_llm"
    return record


# Track handler IDs added by this library (for safe removal)
_library_handler_ids: list[int] = []

# --------------------------------------------------------------


# Do NOT add handlers on import: libraries must not configure logging. Users
# call enable_debug_logging() or add their own loguru handler.
logger.disable("fsm_llm")

#: Top-level packages whose log output is library output. loguru's
#: `disable("fsm_llm")` matches `fsm_llm` and every submodule and subpackage, so
#: the one disable above silences all of them; `setup_logging()` and
#: `enable_debug_logging()` re-enable every name listed here.
# One name only: no subpackage here and no logger.disable("fsm_llm.<sub>") anywhere (enable("fsm_llm") would no longer re-enable it).
LIBRARY_LOGGER_NAMES: tuple[str, ...] = ("fsm_llm",)


def enable_library_logging() -> None:
    """Re-enable log output of every package in ``LIBRARY_LOGGER_NAMES``."""
    for name in LIBRARY_LOGGER_NAMES:
        logger.enable(name)


def _is_level(name: str) -> bool:
    try:
        logger.level(name)
    except ValueError:
        return False
    return True


#: ``(env name, folded value)`` of every bad env setting already reported, so a
#: notice prints once per distinct bad value per process, not once per call.
_REPORTED_BAD_SETTINGS: set[tuple[str, str]] = set()

#: The level a direct ``setup_logging()`` uses for an env level it cannot read
#: (``WARN``, ``FATAL``, a typo). An env level is usually set to NARROW the
#: output, so the fallback is the quiet end of the usual range, never the DEBUG
#: default of an unset variable. A command passes its own default instead.
_BAD_ENV_LEVEL_FALLBACK = "WARNING"


def _setting(
    value: str | None,
    env_name: str,
    default: str,
    *,
    fold: Callable[[str], str],
    is_valid: Callable[[str], bool],
    bad_env_default: str | None = None,
) -> str:
    """The first non-blank of ``value`` and the env var, case-folded, else ``default``.

    An explicit ``value`` is returned as is (the caller refuses a bad one). An env
    value that ``is_valid`` rejects is reported on stderr, once per distinct value per
    process, and ``bad_env_default`` (or ``default``) is used. Never raises.
    """
    text = (value or "").strip()
    if text:
        return fold(text)
    text = fold((os.environ.get(env_name) or "").strip())
    if not text:
        return default
    if not is_valid(text):
        fallback = default if bad_env_default is None else bad_env_default
        if (env_name, text) not in _REPORTED_BAD_SETTINGS:
            _REPORTED_BAD_SETTINGS.add((env_name, text))
            print(
                f"fsm_llm: ignoring unknown {env_name}={text!r}; using {fallback}",
                file=sys.stderr,
            )
        return fallback
    return text


def setup_cli_logging(default_level: str) -> int:
    """Turn on library log output at a command-line process entry point.

    ``default_level`` is the loguru level used when ``FSM_LLM_LOG_LEVEL`` is
    unset, blank or not a loguru level (a bad env value is reported on stderr,
    not raised). Removes loguru's default handler (id 0) if it is still there,
    then registers one stderr handler through ``setup_logging``. Returns that
    handler id, or -1 when a matching library handler already exists.
    """
    # Call this ONLY from a process entry point, never from library code (it enables "fsm_llm" globally); handler 0 goes, or lines print twice.
    try:
        logger.remove(0)
    except ValueError:
        pass
    level = _setting(
        None, ENV_LOG_LEVEL, default_level, fold=str.upper, is_valid=_is_level
    )
    return setup_logging(level=level)


_LOGURU_OFF = ("0", "false", "no", "n", "nok", "off")  # loguru's false spellings


def _is_library_record(record) -> bool:
    return (record["name"] or "").split(".")[0] in LIBRARY_LOGGER_NAMES


class _LiveStderr:
    on = False  # True while the host sink below is registered (see stop)

    def __getattr__(self, name):
        return getattr(sys.stderr, name)

    def stop(self):  # called by loguru when the handler is removed
        _LiveStderr.on = False


def library_only(rec):
    """Library records, and host records while no host sink is registered."""
    return (_is_library_record(rec) or not _LiveStderr.on) and prepare_log_record(rec)


def replace_default_handler() -> None:
    """Replace loguru's default stderr sink (id 0) by one that skips library records.

    A no-op when id 0 is gone or ``LOGURU_AUTOINIT`` is off (it is the host's own).
    """
    # Do NOT replace id 0 without an equivalent sink, copy loguru's default format, or hand it sys.stderr itself (the proxy resolves it at write time).
    if os.environ.get("LOGURU_AUTOINIT", "true").lower() in _LOGURU_OFF:
        return
    try:
        logger.remove(0)
    except ValueError:
        return
    _LiveStderr.on = True
    logger.add(_LiveStderr(), filter=lambda r: not _is_library_record(r))


# --------------------------------------------------------------

# The one dedup registry of every sink, keyed so that a legitimately DIFFERENT
# second sink (stdout then stderr, human then json, another log directory) still
# registers.
_stream_handler_ids: dict[str, int] = {}


def _sink_key(sink: str, format: str, context: bool, log_dir: str) -> str:
    """The key ``_stream_handler_ids`` is indexed by.

    A stream sink is its (sink, format, context). A file sink is its (format,
    resolved directory): ``context`` does not change what a file line holds.
    """
    if sink == LOG_SINK_FILE:
        return f"{sink}|{format}|{os.path.abspath(log_dir)}"
    return f"{sink}|{format}|{context}"


def _log_json_default(obj: object) -> str:
    """``json.dumps(default=...)`` fallback for a JSON log line.

    Dates and times render as ISO-8601; every other non-JSON-native value
    renders as a type-name placeholder, never its ``str()``.
    """
    # Do NOT use `default=str` here (an extra's `__str__` went into shipped JSON logs) and do NOT log from this hook (it runs inside a log sink).
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat()
    return f"<non-serializable: {type(obj).__name__}>"


def _record_to_json(record) -> str:
    """Convert a log record to one flat JSON line (JSONL)."""
    extra = record["extra"]
    entry = {
        "timestamp": record["time"].isoformat(),
        "level": record["level"].name,
        "message": record["message"],
        "module": record["name"],
        "function": record["function"],
        "line": record["line"],
    }
    # Include all extra fields (conversation_id, package, agent_type, etc.);
    # a bound extra named like a core field above cannot replace it.
    for key, value in extra.items():
        entry.setdefault(key, value)
    if record["exception"] is not None:
        exc = record["exception"]
        entry["exception_type"] = (
            exc.type.__name__ if exc.type is not None else "Unknown"
        )
        entry["exception_message"] = str(exc.value) if exc.value is not None else ""
    return json.dumps(entry, default=_log_json_default)


def _make_json_sink(target):
    """Create a callable sink that writes JSONL to a stream."""

    def sink(message):
        line = _record_to_json(message.record)
        target.write(line + "\n")
        target.flush()

    return sink


_SINKS = (LOG_SINK_STDERR, LOG_SINK_STDOUT, LOG_SINK_FILE)
_FORMATS = (LOG_FORMAT_HUMAN, LOG_FORMAT_JSON)


def _json_file_format(record) -> str:
    """loguru ``format`` callable of a JSON file sink: the JSONL line as a literal template."""
    # Do NOT stash the rendered line in record["extra"]: loguru hands every handler the SAME record, so a later JSON sink copied it.
    # Write `<` as the JSON escape `\u003c` (loguru parses the result as markup), never a backslash escape, and do NOT end the template with `{exception}`.
    line = _record_to_json(record)
    escaped = line.replace("{", "{{").replace("}", "}}")
    return escaped.replace("<", "\\u003c") + "\n"


def _add_file_sink(
    format: str,
    log_dir: str,
    *,
    rotation: str,
    retention: str,
    compression: str,
    **shared: Any,
) -> int:
    """Register the rotating file sink of *format* in *log_dir* (created); the handler id."""
    os.makedirs(log_dir, exist_ok=True)
    return logger.add(
        os.path.join(log_dir, LOG_DEFAULT_FILE_PATTERN),
        format=_json_file_format if format == LOG_FORMAT_JSON else LOG_FILE_FORMAT,
        rotation=rotation,
        retention=retention,
        compression=compression,
        filter=prepare_log_record,
        **shared,
    )


def _add_stream_sink(sink: str, format: str, context: bool, **shared: Any) -> int:
    """Register the stdout or stderr sink of *format*; the handler id."""
    output = sys.stdout if sink == LOG_SINK_STDOUT else sys.stderr
    if format == LOG_FORMAT_JSON:
        return logger.add(
            _make_json_sink(output), filter=prepare_log_record, colorize=False, **shared
        )
    return logger.add(
        output,
        format=LOG_HUMAN_FORMAT_WITH_CONTEXT if context else LOG_HUMAN_FORMAT,
        filter=prepare_log_record if sink == LOG_SINK_STDOUT else library_only,
        colorize=True,
        **shared,
    )


def setup_logging(
    *,
    sink: str = LOG_SINK_STDERR,
    format: str | None = None,
    level: str | None = None,
    log_dir: str = "logs",
    rotation: str = LOG_DEFAULT_ROTATION,
    retention: str = LOG_DEFAULT_RETENTION,
    compression: str = LOG_DEFAULT_COMPRESSION,
    context: bool = False,
) -> int:
    """Configure logging for fsm_llm and return the handler id.

    Args:
        sink: "stderr", "stdout" or "file".
        format: "human" (colored text) or "json" (JSONL). ``None`` reads
            ``FSM_LLM_LOG_FORMAT``, defaulting to "human".
        level: A loguru level name, any case. ``None`` or blank reads
            ``FSM_LLM_LOG_LEVEL``, defaulting to "DEBUG". An env level that is
            not a loguru level (``WARN``, ``FATAL``) is reported once on stderr
            and read as "WARNING".
        log_dir: Directory for log files (only used when sink="file").
        rotation: File rotation trigger (e.g. "10 MB", "00:00", "1 week").
        retention: How long to keep old log files (e.g. "1 month").
        compression: Compression for rotated files (e.g. "zip", "gz").
        context: Include conversation_id in the human format (the JSON format
            always holds it).

    Returns the handler id (for ``logger.remove()``), or -1 when a handler for
    the same (sink, format, context) already exists (for a file sink: the same
    format and resolved ``log_dir``). It is left untouched, so this call's
    ``level`` is NOT applied to it.

    Raises ``ValueError`` when ``sink`` or the resolved ``format`` is not one of
    the ``LOG_SINK_*`` / ``LOG_FORMAT_*`` values or the level is not a loguru
    level; nothing is registered then.
    """
    resolved_level = _setting(
        level,
        ENV_LOG_LEVEL,
        LOG_DEFAULT_LEVEL,
        fold=str.upper,
        is_valid=_is_level,
        bad_env_default=_BAD_ENV_LEVEL_FALLBACK,
    )
    resolved_format = _setting(
        format,
        ENV_LOG_FORMAT,
        LOG_FORMAT_HUMAN,
        fold=str.lower,
        is_valid=_FORMATS.__contains__,
    )
    if sink not in _SINKS:
        raise ValueError(f"unknown log sink {sink!r}; use one of {', '.join(_SINKS)}")
    if resolved_format not in _FORMATS:
        raise ValueError(
            f"unknown log format {resolved_format!r}; use one of {', '.join(_FORMATS)}"
        )

    enable_library_logging()
    # A liveness check, not a module-level bool: it must self-heal when a caller removes handlers, and it must tell two sinks apart.
    sink_key = _sink_key(sink, resolved_format, context, log_dir)
    existing_id = _stream_handler_ids.get(sink_key)
    if existing_id is not None and existing_id in _library_handler_ids:
        return -1

    shared: dict[str, Any] = {"level": resolved_level, "diagnose": False}
    if sink == LOG_SINK_FILE:
        handler_id = _add_file_sink(
            resolved_format,
            log_dir,
            rotation=rotation,
            retention=retention,
            compression=compression,
            **shared,
        )
    else:
        handler_id = _add_stream_sink(sink, resolved_format, context, **shared)

    # Recorded only once logger.add succeeded: a failed add (bad level, bad
    # log_dir) must not block a later attempt at the same sink.
    _stream_handler_ids[sink_key] = handler_id
    replace_default_handler()  # after the sink is added: a raising call keeps id 0
    _library_handler_ids.append(handler_id)
    return handler_id


# --------------------------------------------------------------


def reset_handlers() -> None:
    """Remove every handler this library registered and reset its bookkeeping.

    Handlers the caller added with ``logger.add`` are left alone. Never raises.
    """
    for handler_id in _library_handler_ids:
        try:
            logger.remove(handler_id)
        except ValueError:
            pass
    # Cleared in place, never rebound: callers hold these by reference.
    _library_handler_ids.clear()
    _stream_handler_ids.clear()


# --------------------------------------------------------------


def setup_file_logging(log_dir: str = "logs") -> int:
    """Set up rotating file logging: ``setup_logging(sink="file")``.

    Returns that call's handler id (-1 when file logging to ``log_dir`` is
    already set up).
    """
    return setup_logging(sink=LOG_SINK_FILE, log_dir=log_dir)


# --------------------------------------------------------------


def enable_debug_logging() -> None:
    """Enable debug logging for development.

    Drops the handlers this library registered, then registers one human stderr
    handler at DEBUG (whatever ``FSM_LLM_LOG_FORMAT`` says). A later ``setup_logging()``
    with another format or ``context=True`` on stderr adds a second handler.
    """
    # Register through setup_logging() so the handler lands under its own key (no duplicate stderr handler); do NOT re-inline a stream sink or format.
    reset_handlers()
    setup_logging(sink=LOG_SINK_STDERR, format=LOG_FORMAT_HUMAN, level="DEBUG")


# --------------------------------------------------------------
