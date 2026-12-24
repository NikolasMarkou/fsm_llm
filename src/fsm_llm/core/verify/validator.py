"""``FSMValidator``: the validation run (schema, structure, graph) and
``validate_fsm_from_file``. The structure checks are in ``StructureMixin`` and the graph
analysis in ``GraphMixin``.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.loaders import expand_if_template, read_json_object

from .graph import GraphMixin
from .result import FSMValidationResult
from .structure import StructureMixin


class FSMValidator(StructureMixin, GraphMixin):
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
        self.states = fsm_data.get("states", {})
        self.initial_state = fsm_data.get("initial_state", "")
        self.result = FSMValidationResult(self.fsm_name)
        self._reachable_states_cache: set[str] | None = None
        self._definition: FSMDefinition | None = None
        # What stage 0 already refused, so stage 1 reports a structural defect once.
        self._initial_state_refused = False
        self._stated_defects: set[str] = set()

    def validate(self) -> FSMValidationResult:
        """Run the validation and return its ``FSMValidationResult``.

        Stage 0 loads the dict through ``FSMDefinition``; stage 1 checks the
        structure and ends the run when the definition is invalid; stages 2 and 3
        check terminal states, keys and kinds; stages 4 to 6 add INFO lines and
        warnings on complexity, cycles and paths. Never raises on a mapping.
        """
        if self._expansion_error is not None:
            self.result.add_error(f"Template expansion failed: {self._expansion_error}")
            return self.result

        # Stage 0: the loader's own verdict
        self._validate_pydantic_schema()

        # Later stages read the raw dicts, so stop on a type-invalid shape; add no error here (stage 0 already reported it).
        if not self._structure_is_well_typed():
            return self.result

        # Stage 1
        self._validate_fsm_structure()

        if not self.result.is_valid:
            return self.result

        # Stages 2 and 3
        self._validate_terminal_states()
        self._validate_required_context_keys()
        self._validate_handler_only_keys()
        self._validate_kind_states()
        self._validate_unknown_keys()
        self._validate_transition_classification_keys()

        # Stages 4 to 6: analysis, never an error
        self._analyze_state_complexity()
        self._detect_cycles()
        self._analyze_paths()

        return self.result

    def _validate_pydantic_schema(self):
        """Stage 0: load the data through ``FSMDefinition``; every refusal is an ERROR."""
        try:
            self._definition = FSMDefinition(**self.fsm_data)
        except ValidationError as e:
            # Never sort these by pydantic type: whatever is listed here, the loader refused.
            for error in e.errors():
                loc = " → ".join(str(x) for x in error["loc"])
                self.result._add(
                    "error", f"Schema: {loc}: {error['msg']}", code="schema"
                )
                if error["loc"] == ("initial_state",):
                    self._initial_state_refused = True
                raised = error.get("ctx", {}).get("error")
                if raised is not None:
                    self._stated_defects.add(str(raised))
        except Exception as e:
            # The loader raises this same exception, so it is an error; never downgrade it to a warning.
            self.result._add(
                "error",
                f"Schema validation failed: {type(e).__name__}: {e!s}",
                code="schema",
            )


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
