"""``FSMArtifactBuilder``: builds an ``FSMDefinition`` piece by piece."""

from __future__ import annotations

import copy
import re
from collections.abc import Collection
from typing import Any, ClassVar

from pydantic import ValidationError

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.definitions import BuildProgress
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.core.definitions import (
    ASCII_IDENTIFIER_PATTERN,
    BuildError,
    FSMDefinition,
    Role,
    reachable_from,
)
from fsm_llm.core.definitions.role import is_role_name
from fsm_llm.logging import logger

_KEY_NAME = re.compile(ASCII_IDENTIFIER_PATTERN)

# The clause every per-key extraction ends with (D-020, D-021, D-044 of plan 276ef57a): code
# adds it, so a reply that omits it still gets it. Without it the extraction after a
# transition filled the next state's key from the answer to the previous question.
FIELD_EXTRACTION_CLAUSE = (
    "Only if the user states it in this message; otherwise leave it unset."
)
_CLAUSE_TAIL = re.compile(r"otherwise leave (?:it|them) unset", re.IGNORECASE)
# DECISION plan-2026-11-28T175224-276ef57a/D-069
# Every per-key entry also says that a message answering another question gives null: the engine asks
# the next state's key what the SAME message holds, and a 9b stored the day sentence as the reason
# (6 of 6 runs with the clause alone, 0 of 6 with this sentence added). Do NOT rely on the clause
# alone (the model copies it into its own text, so the code adds it only when it is missing), and do
# NOT soften the engine's extraction boilerplate for this: it serves every hand-written FSM.
FIELD_NULL_SENTENCE = "If the message answers a different question, the value is null."
_FIELD_TEXT_CHARS = (
    4000  # an entry holds at most 5000 characters (FieldExtractionConfig)
)


def check_context_key(key: object) -> str:
    """Return ``key`` stripped when it is a context key name a model may use, else raise.

    Contract: ``key`` is any object; the result is the stripped name (an ASCII
    identifier of at most ``MetaDefaults.MAX_KEY_CHARS`` characters, not
    internal-prefixed, not secret-looking by name); a failure is a
    ``BuilderError`` whose message names the key and the rule. The one rule for
    a model-written key: ``required_context_keys`` of a state and the ``key`` of
    a ``when`` gate (``meta_builder/conditions.py``) both go through it.
    """
    if not isinstance(key, str) or not key.strip():
        raise BuilderError(
            f"Context key {key!r} must be a non-empty name: a when gate needs a key "
            "that a state collects in its required_context_keys",
            action="check_context_key",
        )
    name = key.strip()
    if len(name) > MetaDefaults.MAX_KEY_CHARS or not _KEY_NAME.match(name):
        raise BuilderError(
            f"Context key {name[: MetaDefaults.MAX_KEY_CHARS]!r} is not an identifier "
            f"of at most {MetaDefaults.MAX_KEY_CHARS} letters, digits and underscores",
            action="check_context_key",
        )
    if has_internal_prefix(name):
        raise BuilderError(
            f"Context key '{name}' is internal-prefixed and reserved",
            action="check_context_key",
        )
    if is_forbidden_context_entry(name):
        raise BuilderError(
            f"Context key '{name}' looks like a secret and is refused",
            action="check_context_key",
        )
    return name


# DECISION plan-2026-12-04T145454-32019baf/D-018
# the role-name rule lives HERE beside `check_context_key`, and
# `meta_builder/roles.py` re-exports it. `roles.py` imports this module, so `set_role` importing
# the rule from `roles.py` would be an import cycle. Do NOT move it there and do NOT copy the
# rule: it is the loader's own `is_role_name`.
def check_role_name(name: object) -> str:
    """Return ``name`` stripped when it is a role name a model may use, else raise.

    Contract: ``name`` is any object; the result is the stripped name (an ASCII identifier of
    at most ``ROLE_ID_MAX_LENGTH`` characters: ``is_role_name``, the loader's own rule for the
    keys of ``roles``); a failure is a ``BuilderError`` that quotes the name through ``repr``,
    cut, so no control character reaches a message. The one rule for a model-written role name:
    ``meta_builder/roles.py`` and ``FSMArtifactBuilder.set_role`` both go through it.
    """
    if isinstance(name, str) and is_role_name(name.strip()):
        return name.strip()
    shown = repr(str(name)[: MetaDefaults.MAX_KEY_CHARS])
    raise BuilderError(
        f"Role name {shown} must be an ASCII identifier (letters, digits and "
        "underscores, not starting with a digit)",
        action="check_role_name",
    )


def _context_keys(keys: object) -> list[str]:
    """``keys`` (a list or tuple of names) checked one by one and de-duplicated in order."""
    if not isinstance(keys, (list, tuple)):
        raise BuilderError(
            "required_context_keys must be a list of key names",
            action="check_context_key",
        )
    return list(dict.fromkeys(check_context_key(k) for k in keys))


def _field_extractions(
    keys: list[str], text: str | None, bool_keys: Collection[str] = ()
) -> list[dict[str, Any]]:
    """One ``field_extractions`` entry per key of ``keys``, each carrying ``text`` and the clause.

    Contract: ``keys`` are names already checked by ``check_context_key``; ``text`` is the
    model's extraction text of the state (or ``None``); ``bool_keys`` are the keys a gate of
    the state compares with ``true`` or ``false`` (``_bool_gate_keys``). Each entry is a
    ``FieldExtractionConfig`` dict: ``field_name`` the key, ``field_type`` ``bool`` for a key of
    ``bool_keys`` and ``str`` for the rest, ``extraction_instructions`` =
    ``Extract the '<key>' field. <text> Only if the user states it in this message; otherwise
    leave it unset. If the message answers a different question, the value is null.`` (the clause is
    not repeated when ``text`` already ends a sentence with "otherwise leave it unset" or "them
    unset", the last sentence not when ``text`` says "different question", ``text`` gets a full stop
    before what follows, and it is cut at 4000 characters). Never raises.
    """
    base = (text or "").strip()[:_FIELD_TEXT_CHARS]
    has_clause = _CLAUSE_TAIL.search(base) is not None
    if base and base[-1] not in ".!?;:":
        base += "."
    has_null = "different question" in base.lower()
    return [
        {
            "field_name": key,
            "field_type": "bool" if key in bool_keys else "str",
            "extraction_instructions": " ".join(
                part
                for part in (
                    f"Extract the '{key}' field.",
                    base,
                    "" if has_clause else FIELD_EXTRACTION_CLAUSE,
                    "" if has_null else FIELD_NULL_SENTENCE,
                )
                if part
            ),
        }
        for key in keys
    ]


class FSMArtifactBuilder:
    """Incrementally builds an FSMDefinition.

    Interface contract: every ``set_*``/``add_*``/``update_*``/``remove_*`` mutator returns
    ``self`` (fluent) and records soft warnings, read once with ``take_warnings()``. A mutator
    raises ``BuilderError`` at call time only for an unusable argument (empty id, unknown
    target); this is the one carve-out from "validate in ``build()``", kept so the LLM tools
    give per-call feedback. ``build()`` is strict: ``BuildError`` unless ``validate_complete()``
    is empty, else a deep copy of ``to_dict()``. ``MetaBuilderAgent`` uses the non-raising
    ``validate_complete()`` instead. A subclass need not call ``super().__init__()``: the
    warnings list is lazy.
    """

    def __init__(self) -> None:
        super().__init__()
        self.name: str | None = None
        self.description: str | None = None
        self.persona: str | None = None
        self.initial_state: str | None = None
        self.states: dict[str, dict[str, Any]] = {}

    # DECISION plan-2026-10-02T105536-042b086f/D-012
    # Do NOT make this a class-level list (all instances would share it) and do NOT
    # drop the property to require super().__init__() (the tools must work for
    # subclasses that skip it). See decisions.md D-012.
    @property
    def _warnings(self) -> list[str]:
        # Lazy so a subclass that skips ``super().__init__()`` still works. Kept
        # per instance in ``__dict__`` (not a class-level list, which all
        # instances would share), so deepcopy and pickle see a plain list.
        warnings: list[str] = self.__dict__.setdefault("_warnings", [])
        return warnings

    @_warnings.setter
    def _warnings(self, value: list[str]) -> None:
        self.__dict__["_warnings"] = value

    def take_warnings(self) -> list[str]:
        """Return the warnings recorded since the last call, and clear them."""
        warnings, self._warnings = self._warnings, []
        return warnings

    @property
    def _extraction_text(self) -> dict[str, str]:
        """The model's extraction text per state (lazy, as ``_warnings``), kept so an update
        re-derives the entries."""
        text: dict[str, str] = self.__dict__.setdefault("_extraction_text_by_state", {})
        return text

    @property
    def roles(self) -> dict[str, dict[str, Any]]:
        """The roles of the document by name (lazy, as ``_extraction_text``: a subclass that skips
        ``__init__`` still has the table). Empty unless the operator enabled roles for the
        build; ``to_dict`` writes them only when there are some."""
        table: dict[str, dict[str, Any]] = self.__dict__.setdefault("_role_table", {})
        return table

    # -- Mutation methods ---------------------------------------------------

    def set_overview(
        self,
        name: str,
        description: str,
        persona: str | None = None,
    ) -> FSMArtifactBuilder:
        """Set basic FSM metadata. Warnings go to ``take_warnings()``; returns self."""
        warnings: list[str] = []
        self.name = name.strip()
        self.description = description.strip()
        if persona:
            self.persona = persona.strip()
        if not self.name:
            warnings.append("FSM name cannot be empty")
        if not self.description:
            warnings.append("FSM description cannot be empty")
        self._warnings.extend(warnings)
        return self

    def add_state(
        self,
        state_id: str,
        description: str,
        purpose: str,
        extraction_instructions: str | None = None,
        response_instructions: str | None = None,
        required_context_keys: list[str] | None = None,
        role: str | None = None,
    ) -> FSMArtifactBuilder:
        """Add a state. Warnings go to ``take_warnings()``; returns self.

        ``required_context_keys`` are the names Pass 1 extracts in this state; each
        goes through ``check_context_key`` (a bad one raises ``BuilderError`` and
        adds nothing). A state with keys carries ``extraction_instructions`` as one
        ``field_extractions`` entry per key and no state-level text; a state with no key
        keeps the text as ``extraction_instructions``. ``role`` names a role of ``roles``
        (``set_role``) the state wears; one the table does not hold is a ``BuilderError``.
        """
        warnings: list[str] = []
        state_id = state_id.strip()

        if not state_id:
            # DECISION plan-2026-10-02T052921-89b03f61/D-005
            # Call-time BuilderError refusals (here and in every mutator below)
            # are the one carve-out from "validate only in build()". Do NOT
            # move them into build(): the LLM tools and _assemble_* need
            # per-call feedback, and a bad model reply must skip one item, not
            # abort the whole artifact.
            raise BuilderError("State ID cannot be empty", action="add_state")
        keys = _context_keys(required_context_keys or [])
        if role is not None:
            role = check_role_name(role)
            if role not in self.roles:
                raise BuilderError(
                    f"State '{state_id}' role '{role}' is not defined in roles",
                    action="add_state",
                )
        if state_id in self.states:
            warnings.append(f"State '{state_id}' already exists; overwriting")

        self.states[state_id] = {
            "id": state_id,
            "description": description.strip(),
            "purpose": purpose.strip(),
            "transitions": [],
        }
        self._extraction_text[state_id] = (extraction_instructions or "").strip()
        if response_instructions:
            self.states[state_id]["response_instructions"] = (
                response_instructions.strip()
            )
        if keys:
            self.states[state_id]["required_context_keys"] = keys
        if role is not None:
            self.states[state_id]["role"] = role
        self._apply_extraction(state_id)

        # Auto-set initial state if this is the first state
        if len(self.states) == 1 and self.initial_state is None:
            self.initial_state = state_id
            warnings.append(
                f"Auto-set initial state to '{state_id}' (first state added)"
            )

        logger.debug(f"Added state '{state_id}' to FSM builder")
        self._warnings.extend(warnings)
        return self

    def _apply_extraction(self, state_id: str) -> None:
        """Write the extraction text of ``state_id`` where it belongs.

        # DECISION plan-2026-11-28T175224-276ef57a/D-044
        # A state with required keys carries its text as one ``field_extractions`` entry per
        # key and NO state-level ``extraction_instructions``: the state-level text is what
        # starts the engine's additive bulk pass, which minted keys no state declares (15 of
        # 15 builds) and a second copy of each value (12 of 15). Do NOT put the text back at
        # state level, do NOT restrict the engine pass instead (D-033: the engine is not
        # changed), and do NOT drop the clause from the entries (the extraction after a
        # transition filled the next key from the previous answer, D-020). A state with no
        # key takes the keys its gated edges read (D-046: the gate is the one key it must
        # collect for the edge to pass); with no gate either it keeps the text at state level.
        """
        if state_id not in self._extraction_text:
            return  # a state written into ``states`` by hand has no recorded text: untouched
        state, text = self.states[state_id], self._extraction_text[state_id]
        keys = state.get("required_context_keys") or self._gate_keys(state)
        state.pop("extraction_instructions", None)
        state.pop("field_extractions", None)
        if keys:
            state["field_extractions"] = _field_extractions(
                keys, text, self._bool_gate_keys(state)
            )
        elif text:
            state["extraction_instructions"] = text

    @staticmethod
    def _bool_gate_keys(state: dict[str, Any]) -> set[str]:
        """Keys an edge of ``state`` compares ``==`` or ``!=`` with the word true or false.

        # DECISION plan-2026-11-28T175224-276ef57a/D-067
        # A yes/no key is a ``bool`` extraction: as ``str`` the model wrote "yes please" and
        # the gate ``== "true"`` never passed. Do NOT widen the evaluator or
        # ``parse_bool_word`` to read "yes" as true.
        """
        logic = [
            c.get("logic") or {}
            for e in state["transitions"]
            for c in e.get("conditions") or []
        ]
        return {
            str(args[0].get("var"))
            for lg in logic
            for args in (lg.get("==") or lg.get("!="),)
            if isinstance(args, list)
            and len(args) == 2
            and isinstance(args[0], dict)
            and str(args[1]).lower() in ("true", "false")
        }

    @staticmethod
    def _gate_keys(state: dict[str, Any]) -> list[str]:
        """The context keys the edges of ``state`` are gated on (``requires_context_keys``), in
        order, de-duplicated; a name that fails ``check_context_key`` is left out."""
        found: list[str] = []
        for edge in state["transitions"]:
            for cond in edge.get("conditions") or []:
                for key in cond.get("requires_context_keys") or []:
                    try:
                        found.append(check_context_key(key))
                    except BuilderError:
                        continue
        return list(dict.fromkeys(found))

    def set_role(self, name: str, role: dict[str, Any]) -> FSMArtifactBuilder:
        """Define (or replace) the role ``name``; returns self.

        Contract: ``role`` is the dict ``roles/compile_role`` returns (only the fields a builder
        may write, already checked against the operator's facts); here the name goes through
        ``check_role_name``, at most ``MetaDefaults.MAX_ROLES`` roles are held, and the loader's
        own ``Role`` has the last word. Any failure is a ``BuilderError`` and changes nothing.
        """
        name = check_role_name(name)
        if name not in self.roles and len(self.roles) >= MetaDefaults.MAX_ROLES:
            raise BuilderError(
                f"At most {MetaDefaults.MAX_ROLES} roles are allowed", action="set_role"
            )
        try:
            Role.model_validate(role)
        except ValidationError as e:
            raise BuilderError(
                f"Role '{name}' is not a role: {e.errors()[0]['msg']}",
                action="set_role",
            ) from e
        self.roles[name] = copy.deepcopy(role)
        return self

    def remove_state(self, state_id: str) -> FSMArtifactBuilder:
        """Remove a state. A missing item is a no-op; returns self."""
        if state_id not in self.states:
            return self

        del self.states[state_id]
        self._extraction_text.pop(state_id, None)

        # Clean up transitions pointing to this state
        for sid, state in self.states.items():
            state["transitions"] = [
                t for t in state["transitions"] if t["target_state"] != state_id
            ]
            self._apply_extraction(sid)

        # Clear initial state if it was removed
        if self.initial_state == state_id:
            self.initial_state = None

        logger.debug(f"Removed state '{state_id}' from FSM builder")
        return self

    def update_state(self, state_id: str, **fields: Any) -> FSMArtifactBuilder:
        """Update fields on an existing state. Warnings go to ``take_warnings()``; returns self."""
        if state_id not in self.states:
            raise BuilderError(
                f"State '{state_id}' not found",
                action="update_state",
            )

        warnings: list[str] = []
        allowed = {
            "description",
            "purpose",
            "extraction_instructions",
            "response_instructions",
            "required_context_keys",
        }

        for key, value in fields.items():
            if key not in allowed:
                warnings.append(f"Ignoring unknown field '{key}'")
                continue
            if value is None:
                warnings.append(f"Ignoring None value for '{key}'")
                continue
            if key == "required_context_keys":
                self.states[state_id][key] = _context_keys(value)
                continue
            if key == "extraction_instructions":
                self._extraction_text[state_id] = str(value).strip()
                continue
            if not isinstance(value, str):
                warnings.append(
                    f"Field '{key}' should be a string, "
                    f"got {type(value).__name__}; converting"
                )
                value = str(value)
            value = value.strip()
            self.states[state_id][key] = value

        self._apply_extraction(state_id)
        self._warnings.extend(warnings)
        return self

    def add_transition(
        self,
        from_state: str,
        target_state: str,
        description: str,
        priority: int = MetaDefaults.DEFAULT_PRIORITY,
        conditions: list[dict[str, Any]] | None = None,
    ) -> FSMArtifactBuilder:
        """Add a transition between states; returns self."""
        if from_state not in self.states:
            raise BuilderError(
                f"Source state '{from_state}' not found",
                action="add_transition",
            )
        if target_state not in self.states:
            raise BuilderError(
                f"Target state '{target_state}' not found",
                action="add_transition",
            )

        transition: dict[str, Any] = {
            "target_state": target_state,
            "description": description.strip(),
            "priority": priority,
        }

        if conditions:
            transition["conditions"] = conditions

        self.states[from_state]["transitions"].append(transition)
        self._apply_extraction(from_state)
        logger.debug(f"Added transition '{from_state}' -> '{target_state}'")
        return self

    def remove_transition(
        self, from_state: str, target_state: str
    ) -> FSMArtifactBuilder:
        """Remove a transition. A missing item is a no-op; returns self."""
        if from_state not in self.states:
            return self

        original = self.states[from_state]["transitions"]
        filtered = [t for t in original if t["target_state"] != target_state]
        if len(filtered) == len(original):
            return self

        self.states[from_state]["transitions"] = filtered
        self._apply_extraction(from_state)
        return self

    def set_initial_state(self, state_id: str) -> FSMArtifactBuilder:
        """Set the initial state; returns self."""
        if state_id not in self.states:
            raise BuilderError(
                f"State '{state_id}' not found",
                action="set_initial_state",
            )
        self.initial_state = state_id
        return self

    # -- Serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Produce dict compatible with FSMDefinition."""
        result: dict[str, Any] = {
            "name": self.name or "unnamed_fsm",
            "description": self.description or "No description",
            "initial_state": self.initial_state or "",
            "version": FSMDefinition.model_fields["version"].default,
            "states": dict(self.states),
        }
        if self.persona:
            result["persona"] = self.persona
        # a build with no role writes no key: the document is as it ever was
        if self.roles:
            result["roles"] = copy.deepcopy(self.roles)
        return result

    def build(self) -> dict[str, Any]:
        """Return a deep copy of ``to_dict()``; ``BuildError`` if incomplete."""
        errors = self.validate_complete()
        if errors:
            raise BuildError(f"Incomplete fsm: {'; '.join(errors)}", errors=errors)
        return copy.deepcopy(self.to_dict())

    # -- Validation ---------------------------------------------------------

    def validate_partial(self) -> list[str]:
        """Return warnings about the current partial state."""
        warnings: list[str] = []

        if not self.name:
            warnings.append("FSM name not set")
        if not self.description:
            warnings.append("FSM description not set")
        if not self.states:
            warnings.append("No states defined yet")
        if self.initial_state and self.initial_state not in self.states:
            warnings.append(f"Initial state '{self.initial_state}' does not exist")

        return warnings

    def validate_complete(self) -> list[str]:
        """Attempt to create FSMDefinition and check reachability."""
        errors: list[str] = []

        if not self.name:
            errors.append("FSM name is required")
        if not self.description:
            errors.append("FSM description is required")
        if not self.states:
            errors.append("At least one state is required")
        if not self.initial_state:
            errors.append("Initial state is required")

        if errors:
            return errors

        # Structural validation via FSMDefinition. Its own structure validator
        # (dangling targets, orphans) runs only when no field failed, and it
        # then reports the defect itself (empty ``loc``): do not say it again.
        structure_checked = True
        try:
            FSMDefinition(**self.to_dict())
        except ValidationError as e:
            for err in e.errors():
                loc = " -> ".join(str(part) for part in err["loc"])
                errors.append(f"{loc}: {err['msg']}")
                structure_checked = structure_checked and not err["loc"]
        except (TypeError, KeyError, ValueError) as e:
            errors.append(str(e))
            structure_checked = False

        # A field error stopped that check: reachability and targets here.
        if (
            not structure_checked
            and self.initial_state
            and self.initial_state in self.states
        ):
            reachable = reachable_from(
                {
                    sid: [
                        target
                        for t in state["transitions"]
                        if (target := t.get("target_state", ""))
                    ]
                    for sid, state in self.states.items()
                },
                [self.initial_state],
            )

            unreachable = set(self.states.keys()) - reachable
            if unreachable:
                errors.append(
                    f"Unreachable states (not connected from initial state): "
                    f"{', '.join(sorted(unreachable))}"
                )

            # Check transitions point to existing states
            for sid in self.states:
                for t in self.states[sid]["transitions"]:
                    target = t.get("target_state", "")
                    if target and target not in self.states:
                        errors.append(
                            f"State '{sid}' has transition to non-existent "
                            f"state '{target}'"
                        )

        return errors

    # -- Progress -----------------------------------------------------------

    def get_missing_fields(self) -> list[str]:
        """Return list of required things still missing."""
        missing: list[str] = []
        if not self.name:
            missing.append("FSM name")
        if not self.description:
            missing.append("FSM description")
        if not self.states:
            missing.append("At least one state")
        elif not self.initial_state:
            missing.append("Initial state")
        else:
            # Check if we have at least one terminal state
            has_terminal = any(not s["transitions"] for s in self.states.values())
            if not has_terminal:
                missing.append(
                    "At least one terminal state (state with no outgoing transitions)"
                )

            # Check states have basic fields
            for sid, s in self.states.items():
                if not s.get("description"):
                    missing.append(f"Description for state '{sid}'")
                if not s.get("purpose"):
                    missing.append(f"Purpose for state '{sid}'")

        return missing

    # How many items ``get_missing_fields`` can name: the denominator of ``get_progress``.
    _TOTAL_REQUIRED: ClassVar[int] = (
        5  # name, description, initial state, a state, a terminal
    )

    def get_progress(self) -> BuildProgress:
        """Progress: ``_TOTAL_REQUIRED`` items, one short per missing field."""
        missing = self.get_missing_fields()
        total = self._TOTAL_REQUIRED
        return BuildProgress(
            total_required=total,
            completed=total - min(len(missing), total),
            missing=missing,
            warnings=self.validate_partial(),
        )

    def get_summary(self, detail_level: str = "full") -> str:
        """Human-readable summary for LLM context injection.

        Args:
            detail_level: One of ``"minimal"`` (names + counts),
                ``"standard"`` (names + short descriptions + targets),
                or ``"full"`` (everything including instructions); any other
                value reads as ``"full"``.
        """
        if detail_level == "minimal":
            return self._get_minimal_summary()
        if detail_level == "standard":
            return self._get_standard_summary()
        return self._get_full_summary()

    def _missing_line(self) -> list[str]:
        """The ``Missing: ...`` tail of the minimal and standard summaries."""
        missing = self.get_missing_fields()
        return [f"Missing: {', '.join(missing)}"] if missing else []

    def _still_missing_lines(self) -> list[str]:
        """The ``Still missing:`` tail of the full summary."""
        missing = self.get_missing_fields()
        if not missing:
            return []
        return ["\nStill missing:", *(f"  - {m}" for m in missing)]

    @staticmethod
    def _node_markers(node_id: str, node: dict[str, Any], initial: str | None) -> str:
        """``[INITIAL]`` / ``[TERMINAL]`` for a state of the graph."""
        marker = " [INITIAL]" if node_id == initial else ""
        return marker + (" [TERMINAL]" if not node["transitions"] else "")

    def _get_minimal_summary(self) -> str:
        return "\n".join(
            [
                "=== FSM Builder Status ===",
                f"Name: {self.name or '(not set)'} | Initial: {self.initial_state or '(not set)'}",
                *self._minimal_lines(),
                *self._missing_line(),
            ]
        )

    def _minimal_lines(self) -> list[str]:
        """The state list and edge count of the minimal summary."""
        if not self.states:
            return ["States: none yet"]
        labels = [
            sid + self._node_markers(sid, s, self.initial_state)
            for sid, s in self.states.items()
        ]
        edges = sum(len(s["transitions"]) for s in self.states.values())
        return [
            f"States ({len(self.states)}): {', '.join(labels)}",
            f"Transitions: {edges} defined",
        ]

    def _get_standard_summary(self) -> str:
        parts: list[str] = [
            "=== FSM Builder Status ===",
            f"Name: {self.name or '(not set)'}",
            f"Initial state: {self.initial_state or '(not set)'}",
            f"States ({len(self.states)}):",
        ]
        for sid, state in self.states.items():
            marker = self._node_markers(sid, state, self.initial_state)
            desc = state.get("description", "")[: MetaDefaults.SUMMARY_LINE_WIDTH]
            parts.append(f"  - {sid}{marker}: {desc}")
            for t in state["transitions"]:
                parts.append(f"    -> {t['target_state']}")
        return "\n".join([*parts, *self._missing_line()])

    def _get_full_summary(self) -> str:
        parts: list[str] = []

        parts.append("=== FSM Builder Status ===")
        parts.append(f"Name: {self.name or '(not set)'}")
        parts.append(f"Description: {self.description or '(not set)'}")
        if self.persona:
            parts.append(f"Persona: {self.persona}")
        parts.append(f"Initial state: {self.initial_state or '(not set)'}")
        if self.roles:
            parts.append(f"Roles ({len(self.roles)}): {', '.join(self.roles)}")
        parts.append(f"States ({len(self.states)}):")

        for sid, state in self.states.items():
            marker = self._node_markers(sid, state, self.initial_state)
            parts.append(
                f"  - {sid}{marker}: {state.get('description', '(no description)')}"
            )

            if self._extraction_text.get(sid):
                parts.append(
                    f"    extraction: {self._extraction_text[sid][: MetaDefaults.SUMMARY_TRUNCATE_WIDTH]}..."
                )
            if state.get("response_instructions"):
                parts.append(
                    f"    response: {state['response_instructions'][: MetaDefaults.SUMMARY_TRUNCATE_WIDTH]}..."
                )
            if state.get("required_context_keys"):
                parts.append(
                    f"    collects: {', '.join(state['required_context_keys'])}"
                )
            if state.get("role"):
                parts.append(f"    role: {state['role']}")

            for t in state["transitions"]:
                cond_count = len(t.get("conditions") or [])
                cond_str = f" ({cond_count} conditions)" if cond_count else ""
                parts.append(
                    f"    -> {t['target_state']}: {t['description']}{cond_str}"
                )

        return "\n".join([*parts, *self._still_missing_lines()])
