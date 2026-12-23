"""The meta-builder document (``documents/meta_builder.json``)."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any


def build_meta_builder_fsm() -> dict[str, Any]:
    """The meta-builder FSM as a fresh dict, read from ``documents/meta_builder.json``.

    The artifact type, the requirements and the build flag live in context, written by the
    driver. Only ``collect`` speaks. A build is ``request`` (a ``call``), ``build`` (the one
    ``llm`` state) and ``judge`` (a ``call``), which ends in ``done``, goes back to ``build``
    while a repair round is open, or rests in ``build_failed`` until the next user turn.
    """
    text = (
        resources.files(__package__)
        .joinpath("documents/meta_builder.json")
        .read_text(encoding="utf-8")
    )
    document: dict[str, Any] = json.loads(text)
    return document
