"""``FSMValidator``, the verdict of the loader plus warnings, and ``validate_fsm_from_file``.
The rules are in ``structure`` and ``graph``."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.loaders import expand_if_template, read_json_object

from .graph import GRAPH_RULES
from .result import FSMValidationResult
from .structure import STRUCTURE_RULES


class FSMValidator:
    """Validates an FSM definition given as a raw dict and reports on its structure.

    ``validate()`` is never stricter than the loader: it reports as an ERROR only
    what makes ``FSMDefinition(**data)`` fail, and everything else as a WARNING or
    an INFO line. It runs no flow analysis; the stricter check is ``check_fsm``.
    A template document and the derived forms are expanded first, so every rule
    judges the definition that will run.
    """

    def __init__(self, fsm_data: dict[str, Any]):
        """Take the FSM definition as a dictionary (it is not mutated)."""
        # A failed template expansion is the one error of `validate()` (`_expansion_error`).
        self._expansion_error: ValueError | None = None
        if isinstance(fsm_data, dict):
            try:
                fsm_data = expand_if_template(fsm_data)
            except ValueError as error:
                # a synthesize state that does not expand is kept as given: the schema stage
                # refuses it in the loader's own words
                if "template" in fsm_data:
                    self._expansion_error = error
                    fsm_data = {k: v for k, v in fsm_data.items() if k == "name"}
        self.fsm_data = fsm_data
        self.fsm_name = fsm_data.get("name", "Unnamed FSM")
        self.result = FSMValidationResult(self.fsm_name)
        self._definition: FSMDefinition | None = None

    def validate(self) -> FSMValidationResult:
        """Run the validation and return its ``FSMValidationResult``.

        The errors are what ``FSMDefinition`` refuses. A definition that loads is then
        read for warnings and INFO lines. Never raises on a mapping.
        """
        if self._expansion_error is not None:
            self.result.add_error(f"Template expansion failed: {self._expansion_error}")
            return self.result
        definition = self._load()
        if definition is not None:
            for rule in (*STRUCTURE_RULES, *GRAPH_RULES):
                rule(definition, self.fsm_data, self.result)
        return self.result

    def _load(self) -> FSMDefinition | None:
        """The loaded definition, or ``None`` with every refusal of the loader as an error."""
        try:
            self._definition = FSMDefinition(**self.fsm_data)
        except ValidationError as e:
            # Never sort these by pydantic type: whatever is listed here, the loader refused.
            for error in e.errors():
                loc = " → ".join(str(x) for x in error["loc"])
                self.result._add(
                    "error", f"Schema: {loc}: {error['msg']}", code="schema"
                )
        except Exception as e:
            self.result._add(
                "error",
                f"Schema validation failed: {type(e).__name__}: {e!s}",
                code="schema",
            )
        return self._definition


def validate_fsm_from_file(json_file: str) -> FSMValidationResult:
    """Validate the FSM definition in the JSON file *json_file*.

    Never raises: a missing file, invalid JSON, text that is not UTF-8 and any
    other failure is an error line of the result.
    """
    result = FSMValidationResult(json_file)
    try:
        fsm_data = read_json_object(json_file)
    except FileNotFoundError:
        result.add_error(f"File '{json_file}' not found")
    except json.JSONDecodeError:
        result.add_error(f"'{json_file}' is not a valid JSON file")
    except UnicodeDecodeError:
        result.add_error(f"'{json_file}' is not valid UTF-8 text")
    except ValueError as e:
        result.add_error(str(e))  # the loader's sentence: not a JSON object
    except Exception as e:
        result.add_error(f"Error validating FSM: {e!s}")
    else:
        try:
            return FSMValidator(fsm_data).validate()
        except Exception as e:
            result.add_error(f"Error validating FSM: {e!s}")
    return result
