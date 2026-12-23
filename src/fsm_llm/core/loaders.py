"""Loading FSM definition files (layer ``core``)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from fsm_llm.core.definitions import FSMDefinition, FSMDefinitionNotFoundError
from fsm_llm.logging import logger


def read_json_object(path: str) -> dict[str, Any]:
    """Read a raw FSM definition file: UTF-8 JSON whose top level is an object.

    The one reader of the loader, the validator and the visualizer; each keeps its
    own wording for a failure. Raises ``OSError`` (the file cannot be opened),
    ``UnicodeDecodeError``, ``json.JSONDecodeError`` and ``ValueError`` (the JSON
    is not an object).
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("FSM definition must be a JSON object")
    return data


def expand_if_template(
    data: dict[str, Any], options: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The one expansion hook, between read and check.

    Returns *data* itself when it holds no ``template`` key and no derived-form
    state, else its expansion: the template, then ``synthesize``, then ``retry``.
    A plain key check decides, so the expander modules load only when needed.
    Raises a ``ValueError`` (``ExpansionError`` for a template).
    """
    if "template" in data:
        from fsm_llm.core.definitions.expand import expand_document

        data = expand_document(data, options)
    return _expand_forms(data)


def _expand_forms(data: dict[str, Any]) -> dict[str, Any]:
    states = data.get("states")
    if not isinstance(states, dict):
        return data
    if any(
        isinstance(state, dict) and "synthesize" in state for state in states.values()
    ):
        from fsm_llm.core.definitions.synthesize_form import expand_synthesize_states

        data = expand_synthesize_states(data)
        states = data.get("states")
    if isinstance(states, dict) and any(
        isinstance(state, dict) and "retry" in state for state in states.values()
    ):
        from fsm_llm.core.definitions.retry_form import expand_retry_states

        data = expand_retry_states(data)
    return data


def load_fsm_from_file(
    path: str, *, options: Mapping[str, Any] | None = None
) -> FSMDefinition:
    """Load and validate the FSM definition in the JSON file *path*.

    A file with a top-level ``template`` header is expanded first; ``options``
    overrides the options the header declares (only for a template file).

    Raises ``FileNotFoundError`` for a missing file and ``ValueError`` for
    everything else: invalid JSON, a failed expansion, an invalid definition.
    """
    logger.info(f"Loading FSM definition from file: {path}")

    try:
        if not os.path.exists(path):
            raise FileNotFoundError(f"FSM definition file not found: {path}")

        fsm_data = read_json_object(path)

        fsm_definition = FSMDefinition(**expand_if_template(fsm_data, options))

        logger.info(f"Successfully loaded FSM definition: {fsm_definition.name}")
        logger.debug(
            f"FSM contains {len(fsm_definition.states)} states, "
            f"initial state: {fsm_definition.initial_state}"
        )

        return fsm_definition

    except FileNotFoundError:
        raise
    except json.JSONDecodeError as e:
        error_msg = f"Invalid JSON in FSM definition file: {e!s}"
        logger.error(error_msg)
        raise ValueError(error_msg) from e
    except Exception as e:
        error_msg = f"Error loading FSM definition from {path}: {e!s}"
        logger.error(error_msg)
        raise ValueError(error_msg) from e


def load_fsm_definition(
    fsm_id_or_path: str, *, options: Mapping[str, Any] | None = None
) -> FSMDefinition:
    """Load the FSM definition at a file path.

    A value that looks like a path (it exists, holds a path separator or ends in
    ``.json``) is loaded with ``load_fsm_from_file``. There is no registry of FSM
    ids: any other value raises ``FSMDefinitionNotFoundError`` (also a
    ``ValueError``).
    """
    if (
        os.path.exists(fsm_id_or_path)
        or "/" in fsm_id_or_path
        or "\\" in fsm_id_or_path
        or fsm_id_or_path.endswith(".json")
    ):
        return load_fsm_from_file(fsm_id_or_path, options=options)

    error = FSMDefinitionNotFoundError(fsm_id_or_path)
    logger.error(str(error))
    raise error
