"""Explicit ``.env`` loading: the one place the library reads a dotenv file.

Importing ``fsm_llm`` reads no ``.env`` file (``llm/providers/litellm.py`` stops litellm doing
it). A host or a CLI that wants one calls :func:`load_env` on purpose, or the
CLIs take ``--env-file PATH``, which calls it.
"""

from __future__ import annotations

import os
from pathlib import Path

import dotenv

__all__ = ["load_env"]


def load_env(
    path: str | os.PathLike[str] | None = None, *, override: bool = False
) -> Path | None:
    """Read a dotenv file into ``os.environ`` and return the file used.

    *path* ``None`` searches for a file named ``.env`` from the CURRENT WORKING
    DIRECTORY upward (never from the package location). With *override* false
    the file sets only the variables the process does not have; true lets it
    replace one that is already set.

    A variable the process holds as an empty or whitespace-only string counts
    as NOT set (as ``llm.resolve_model`` treats ``LLM_MODEL``): the file fills it
    when it gives a non-blank value. To keep a variable deliberately empty
    (``HTTP_PROXY=``), do not name it in the file.

    Returns the ``Path`` read, or ``None`` when *path* is ``None`` and no file
    was found. Raises ``FileNotFoundError`` when an explicit *path* is not an
    existing file. Never logs or returns a value from the file.
    """
    # Opt-in only: no call at import time, no implicit load or env-var switch, no second dotenv import; the search starts at the working directory.
    if path is None:
        found = dotenv.find_dotenv(usecwd=True)
        if not found:
            return None
        target = Path(found)
    else:
        target = Path(os.fspath(path))
        if not target.is_file():
            raise FileNotFoundError(f"No .env file at {target}")
    # A blank process variable does not block the file (one rule for every variable); remove it BEFORE ``load_dotenv``, never fill from ``dotenv_values``.
    held_blank: dict[str, str] = {}
    if not override:
        for name in dotenv.dotenv_values(target, encoding="utf-8"):
            held = os.environ.get(name)
            if held is not None and not held.strip():
                held_blank[name] = held
                del os.environ[name]
    try:
        dotenv.load_dotenv(dotenv_path=target, override=override, encoding="utf-8")
    finally:
        # Only a non-blank file value replaces a blank variable: a blank,
        # valueless or blank-resolving entry leaves the variable as it was.
        for name, held in held_blank.items():
            filled = os.environ.get(name)
            if filled is None or not filled.strip():
                os.environ[name] = held
    return target
