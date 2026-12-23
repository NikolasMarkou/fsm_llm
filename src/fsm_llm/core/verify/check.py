"""``check_fsm``: the one strict check of an FSM definition, and its executable twin.

It composes the loader (``FSMDefinition``), ``FSMValidator``, the data-flow and
liveness analyses of ``flow``, the model-free rules of this module, the role rules
of ``roles`` and the team rules of ``team``. These checks stay outside
``FSMValidator.validate()``, which is never stricter than the loader.
``check_executable`` gives an executable document the same report shape.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from fsm_llm.constants import SAFE_TEXT_CHARS
from fsm_llm.core.definitions import (
    FSMDefinition,
    State,
    Transition,
    logic_has_extra_negation_operands,
)
from fsm_llm.core.loaders import expand_if_template
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.text import capped_lines, safe_text

from .flow import _guaranteed, _proven, analyze_data_flow, analyze_liveness
from .result import _Finding
from .structure import NO_GATING_EDGE
from .validator import FSMValidator

# The flow defects that make an FSM wrong are errors, every other flow code a warning; never move these checks into `FSMValidator.validate()`.
_FLOW_ERRORS = frozenset(
    {
        "undeclared-read",
        "undeclared-input",
        "unresolvable-read",
        "trap",
        "cycle-no-exit",
        "shadowed-edge",
        "permanent-tie",
    }
)
# The errors a hand-written FSM is stored with: the flow defects and the one team error, which
# the loader accepts.
_CHECK_ONLY_ERRORS = _FLOW_ERRORS | {"team-unknown-member"}
# Warnings that are shown and never asked of the model again: design notes, not defects (a
# repair round on one is spent for nothing).
_NOT_REPAIRED = frozenset(
    {"path-exceeds-budget", "ungated-key", "narration-state", "role-taint"}
)
# The codes the validator itself gives (the rest are flow and rule findings of this module).
_VALIDATOR_CODES = frozenset(
    {"schema", "structure", "validator-warning", "ungated-key"}
)
_PASSES_FIRST = "so it passes on the first message"
# What the message and the fix of one repair line each keep, so a long state id in the message
# cannot cut the fix away.
_REPAIR_PART_CHARS = 300
# The longest repair line ``repair_text`` can write: the code and the state (the default cap of
# ``safe_text`` each), the message and the fix and the 8 characters of ``" [", "]: ", " (", ")"``.
# A reader that sanitises a line again caps it at this, so it cannot cut what was kept.
REPAIR_LINE_CHARS = 2 * SAFE_TEXT_CHARS + 2 * _REPAIR_PART_CHARS + 8
# What a repair line adds for a core message that names the defect and not the fix.
_FIXES = (
    (
        "Orphaned states detected",
        "every state except the first must be the target of some edge",
    ),
)
_ASK_WORD = re.compile(r"\bask\b", re.IGNORECASE)
_STATE_IN_MESSAGE = re.compile(r"[Ss]tate '([^']*)'")
# A dangling edge sits at its source: the other state its message names does not exist. Read
# from the text because that message is mostly the loader's, inside a pydantic error.
_DANGLING_FROM = re.compile(r"transition from '([^']*)' to non-existent state")


def _state_of(finding: _Finding) -> str:
    """The state a finding sits at: the one named, else the first in its message, else ``""``."""
    if finding.state is not None:
        return finding.state
    message = finding.message
    match = _DANGLING_FROM.search(message) or _STATE_IN_MESSAGE.search(message)
    return match.group(1) if match else ""


def with_fix(message: str) -> str:
    """``message`` plus, for a core message that names only the defect, the fix in parentheses.

    Any other message is returned unchanged. Never raises.
    """
    for needle, fix in _FIXES:
        if needle in message:
            return f"{message} ({fix})"
    return message


@dataclass(frozen=True)
class CheckFinding:
    """One defect: a ``code``, the ``state`` it sits at (``""`` for the document), one sentence.

    ``fix`` is the repair instruction of a finding that computes its own. ``state``,
    ``message`` and ``fix`` may quote model-authored text: they reach a prompt only
    through ``CheckReport.repair_text``. ``role`` and ``subject`` are set only by
    the role catalog errors (the role and the missing connection, approval or tool
    name), as data for the engine's refusal; they are never shown or dumped.
    """

    severity: Literal["error", "warning"]
    code: str
    state: str
    message: str
    fix: str = ""
    role: str = ""
    subject: str = ""


@dataclass(frozen=True)
class CheckReport:
    """The verdict of a check: ``findings`` in order (validator, flow, rules), the
    validator's ``info`` lines and the FSM name."""

    fsm_name: str
    findings: tuple[CheckFinding, ...] = ()
    info: tuple[str, ...] = ()

    @property
    def errors(self) -> list[str]:
        return [f.message for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[str]:
        return [f.message for f in self.findings if f.severity == "warning"]

    @property
    def load_errors(self) -> list[str]:
        """The errors of the loader and the validator only: what a library save must clear."""
        # This, not `is_valid`, is the save gate; never refuse on a flow error (most shipped example FSMs have one).
        return [
            f.message
            for f in self.findings
            if f.severity == "error" and f.code not in _CHECK_ONLY_ERRORS
        ]

    @property
    def is_valid(self) -> bool:
        """No error: warnings never make an FSM invalid."""
        return not self.errors

    @property
    def needs_repair(self) -> bool:
        """True when a finding is worth asking the model to fix (not a design note)."""
        return bool(self._repairable())

    def as_dict(self) -> dict[str, Any]:
        """The ``fsm-llm-validate`` JSON shape: ``fsm_name, is_valid, errors, warnings, info``."""
        return {
            "fsm_name": self.fsm_name,
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "info": list(self.info),
        }

    def as_verdict(self) -> dict[str, Any]:
        """The shape of ``as_dict`` with the verdict of ``fsm-llm-validate``.

        ``is_valid`` and ``errors`` are ``load_errors``. ``warnings`` are the
        validator's, then the message of every flow and rule finding (a flow error
        never flips ``is_valid``). ``check`` lists those findings.
        """
        extra = [f for f in self.findings if f.code not in _VALIDATOR_CODES]
        own = [
            f.message
            for f in self.findings
            if f not in extra and f.severity == "warning"
        ]
        errors = self.load_errors
        return {
            "fsm_name": self.fsm_name,
            "is_valid": not errors,
            "errors": errors,
            # a load error is in `errors` once (the executable load steps `schema`, `body`, `model`
            # and the adapter's `structure` are extra codes that ARE errors); a flow error is shown
            # here, never as an error
            "warnings": [
                *own,
                *(
                    f.message
                    for f in extra
                    if f.severity == "warning" or f.code in _CHECK_ONLY_ERRORS
                ),
            ],
            "info": list(self.info),
            "check": [
                {
                    "severity": f.severity,
                    "code": f.code,
                    "state": f.state,
                    "message": f.message,
                }
                for f in extra
            ],
        }

    def _repairable(self) -> list[CheckFinding]:
        return [f for f in self.findings if f.code not in _NOT_REPAIRED]

    def repair_text(self, cap: int = 2000) -> str:
        """The repairable findings as text for a repair turn.

        One line each, ``CODE [state]: message (fix)``, at most ``cap`` characters,
        then ``and K more``. Control-stripped and ``[ ] < >`` defanged, so a quoted
        model-authored name cannot spell a fence or tag. Never raises.
        """
        lines: list[str | None] = []
        seen: set[str] = set()
        for f in self._repairable():
            fixed = (
                f"{safe_text(f.message, _REPAIR_PART_CHARS)} "
                f"({safe_text(f.fix, _REPAIR_PART_CHARS)})"
                if f.fix
                else safe_text(with_fix(f.message))
            )
            line = f"{safe_text(f.code)} [{safe_text(f.state)}]: {fixed}"
            lines.append(None if line in seen else line)  # a finding said twice
            seen.add(line)
        return "\n".join(capped_lines(lines, cap, 30))[:cap]


def _gated(edge: Transition) -> bool:
    """True when a condition of ``edge`` reads a key (a gate); a bare description is no gate."""
    return any(
        c.logic is not None or c.requires_context_keys for c in edge.conditions or []
    )


def _router(state: State) -> bool:
    """A state with no extraction whose every edge tests a value: silent by design."""
    tests = [
        any(c.logic is not None for c in e.conditions or []) for e in state.transitions
    ]
    return bool(tests) and all(tests) and not _reads_user(state)


def _reads_user(state: State) -> bool:
    """Whether the conversation of *state* extracts something from the user's message."""
    form = state.conversation
    return form is not None and bool(
        form.extraction_instructions
        or form.required_context_keys
        or form.field_extractions
        or form.classification_extractions
    )


def _rules(states: dict[str, State]) -> list[CheckFinding]:
    """``hollow-state``, ``negation-operands`` and ``silent-state``, over conversation
    states only (the other kinds do not reply or extract the way these rules assume; a state
    with no form is silent by design)."""
    found: list[CheckFinding] = []
    for sid, state in states.items():
        if kind_of(state).name != "conversation":
            continue
        edges, form = state.transitions or [], state.conversation
        if (
            form
            and form.required_context_keys
            and edges
            and not any(map(_gated, edges))
        ):
            found.append(
                CheckFinding(
                    "warning",
                    "hollow-state",
                    sid,
                    f"state '{sid}' declares required_context_keys but every edge out of "
                    "it is unconditional: it moves on without the data",
                )
            )
        found += [
            CheckFinding(
                "warning",
                "negation-operands",
                sid,
                f"edge '{sid}' -> '{e.target_state}' gives '!' or '!!' more than one "
                "operand: '!' reads only the first operand and '!!' is always false "
                "with more than one operand",
                "use one operand, or combine the tests with 'and' or 'or'",
            )
            for e in edges
            if any(
                logic_has_extra_negation_operands(c.logic) for c in e.conditions or []
            )
        ]
        if (
            form is not None
            and not (form.response_instructions or "").strip()
            and not _router(state)
        ):
            found.append(
                CheckFinding(
                    "warning",
                    "silent-state",
                    sid,
                    f"state '{sid}' has no response_instructions: the bot says nothing there",
                )
            )
    return found


def _waits_for(edge: Transition) -> set[str]:
    """The keys ``edge`` waits for when every condition is a bare existence gate.

    Empty for an unconditional edge or one that tests a value.
    """
    keys: set[str] = set()
    for c in edge.conditions or []:
        if c.logic is not None or not c.requires_context_keys:
            return set()
        keys.update(c.requires_context_keys)
    return keys


def _delete_and_redirect(states: dict[str, State], sid: str) -> str:
    """The fix of a pass-through state ``sid``: delete it and redirect the edge into it.

    Names the predecessor and the successor when each is unique, else the generic form.
    """
    into = [p for p, s in states.items() if p != sid and _leads_to(s, sid)]
    out = {e.target_state for e in states[sid].transitions or []} - {sid}
    head = f"Delete state '{sid}'. Point "
    tail = f"and move the question of '{sid}' into "
    if len(into) == 1 and len(out) == 1:
        (p,), (t,) = into, out
        return f"{head}the edge of '{p}' that leads to '{sid}' at '{t}' instead, {tail}'{p}'."
    return f"{head}every edge that leads to '{sid}' at the target of '{sid}' instead, {tail}the state before it."


def _leads_to(state: State, target: str) -> bool:
    return any(e.target_state == target for e in state.transitions or [])


def _pass_through(
    definition: FSMDefinition, inputs: Iterable[str]
) -> list[CheckFinding]:
    """``pass-through-gate``: a state whose gates are already open on entry.

    A conversation state, not the first, whose every edge waits only for keys that
    the edges into it ALREADY GATED ON along every path (``flow``'s guaranteed set),
    so it cannot wait for the user. Existence gates only: a value test may still
    fail, and an unconditional edge is another rule.
    """
    states, given = definition.states, _guaranteed(definition, frozenset(inputs))
    found: list[CheckFinding] = []
    for sid, state in states.items():
        if sid == definition.initial_state or sid not in given:
            continue
        waits = [_waits_for(e) for e in state.transitions or []]
        if state.conversation is None or not (waits and all(waits)):
            continue
        keys = {k for w in waits for k in w}
        if not keys <= given[sid]:
            continue
        key = min(keys)
        setter = next(
            (
                p
                for p, s in states.items()
                if p != sid
                and p in given
                and any(key in _proven(e) for e in s.transitions or [])
            ),
            None,
        )
        by = f"'{setter}' already collects" if setter else "is already set on entry"
        found.append(
            CheckFinding(
                "warning",
                "pass-through-gate",
                sid,
                f"State '{sid}' gates on '{key}', which {by}, {_PASSES_FIRST}",
                _delete_and_redirect(states, sid),
            )
        )
    return found


# `narration-state` is a never-repaired warning of `check_fsm` only: not an error, not in `FSMValidator.validate()`, not widened to every open edge.
def _narration(definition: FSMDefinition) -> list[CheckFinding]:
    """``narration-state``: a conversation state, not the first, that only narrates and whose
    winning edge is open, so it moves on at the user's next message whatever that says.

    The winning edge is open when the edges with no gate name exactly one target at
    their lowest priority ``P``, that target is not the state itself and no gated
    edge at ``P`` names another target. The state only narrates when its
    ``response_instructions`` hold no ``?`` and no whole word ``ask`` and it declares
    no extraction; a state with no ``response_instructions`` is ``silent-state``'s.
    Static: no condition is evaluated.
    """
    found: list[CheckFinding] = []
    for sid, state in definition.states.items():
        edges = state.transitions or []
        if sid == definition.initial_state or not edges:
            continue
        if state.conversation is None or _reads_user(state):
            continue
        open_edges = [e for e in edges if not _gated(e)]
        if not open_edges:
            continue
        floor = min(e.priority for e in open_edges)
        targets = {e.target_state for e in open_edges if e.priority == floor}
        if len(targets) != 1:
            continue
        (target,) = targets
        if target == sid or any(
            e.priority == floor and e.target_state != target for e in edges if _gated(e)
        ):
            continue
        reply = state.conversation.response_instructions or ""
        if not reply.strip():
            continue  # a state that says nothing is `silent-state`, said once
        if "?" in reply or _ASK_WORD.search(reply):
            continue
        found.append(
            CheckFinding(
                "warning",
                "narration-state",
                sid,
                f"state '{sid}' only narrates and its edge to '{target}' has no condition, "
                "so the conversation moves on at the user's next message whatever it says "
                "and the user cannot ask about or discuss this state first",
                # no state id here: the line already names it, and a long id would push the
                # sentence past the 300 characters a prompt line keeps
                f"make the edge to '{target}' wait for a key that this state sets only when "
                "the user asks to go on, or have this state ask a question",
            )
        )
    return found


# `redundant-gate` is a repaired warning of `check_fsm` only: a gated and an open edge to the SAME target with no edge able to win between them.
def _redundant_gates(definition: FSMDefinition) -> list[CheckFinding]:
    """``redundant-gate``: a gated and an open edge to the same target, so the state
    goes there whether the gate holds or not.

    Per state and target: let ``P_o`` be the lowest priority number of the open
    edges to the target and ``P_g`` that of a gated edge to it with ``P_g <= P_o``
    (a gated edge tried after the open one is ``shadowed-edge``'s). The gate is
    redundant when no edge to ANOTHER target is open at ``P_o`` or lower and none is
    gated at a priority from ``P_g`` to ``P_o``. Static: no condition is evaluated.
    """
    found: list[CheckFinding] = []
    for sid, state in definition.states.items():
        edges = state.transitions or []
        if kind_of(state).name != "conversation" or len(edges) < 2:
            continue
        for target in dict.fromkeys(e.target_state for e in edges):
            open_to = [
                e.priority for e in edges if e.target_state == target and not _gated(e)
            ]
            gated_to = [
                e.priority for e in edges if e.target_state == target and _gated(e)
            ]
            if not open_to or not gated_to:
                continue
            reached = min(open_to)
            holds = [p for p in gated_to if p <= reached]
            if not holds:
                continue
            others = [e for e in edges if e.target_state != target]
            if any(not _gated(e) and e.priority <= reached for e in others) or any(
                _gated(e) and min(holds) <= e.priority <= reached for e in others
            ):
                continue
            found.append(
                CheckFinding(
                    "warning",
                    "redundant-gate",
                    sid,
                    f"state '{sid}' has edges to '{target}' with and without a condition, "
                    "so the condition decides nothing",
                    # the imperative first, naming the edge: a text cut at the cap keeps the
                    # part that matters
                    f"remove the edge to '{target}' that has no condition (remove_transition); "
                    "do not delete the conditional edge instead, its key is then no longer "
                    "collected",
                )
            )
    return found


def check_fsm(
    data: Any,
    *,
    inputs: Iterable[str] = (),
    catalog: Any = None,
    options: Mapping[str, Any] | None = None,
) -> CheckReport:
    """Check the FSM definition ``data`` (a dict as loaded from JSON) as a whole.

    ``data`` is never mutated; ``inputs`` are the key names the driver provides at
    the initial state. Never raises for a document; a MALFORMED ``catalog`` (a host
    bug) raises ``ValueError`` first. A document with a ``template`` header is
    EXPANDED with ``options`` first, so the report judges the definition that runs
    (a failed expansion is one ``structure`` error).

    Errors: a loader or validator error and the flow defects of ``_FLOW_ERRORS``.
    Warnings: the validator's, the other flow codes and, on a definition that
    loads, these rules (a bare existence gate counts as a gate):

    - ``hollow-state``: required keys declared and every edge out unconditional.
    - ``silent-state``: no ``response_instructions`` (a router is exempt).
    - ``negation-operands``: ``!`` or ``!!`` with more than one operand.
    - ``pass-through-gate``: every edge out waits only for keys already collected.
    - ``narration-state``: only narrates and its winning edge has no gate (a note).
    - ``redundant-gate``: a gated and an open edge to the SAME target.
    - ``unused-role``: a ``roles`` entry no state names.
    - the team rules (``team.py``) and, given a ``catalog`` (a ``RoleCatalog``, an
      object with ``facts()`` or a facts mapping), the role rules (``roles.py``).
    """
    # lazy: `roles.py` takes `CheckFinding` from this module, so the import cannot sit at the top
    from .roles import catalog_findings, read_facts, unused_role_findings
    from .team import team_findings

    facts = read_facts(catalog) if catalog is not None else None

    if not isinstance(data, dict):
        error = CheckFinding(
            "error", "not-an-object", "", "the FSM must be a JSON object"
        )
        return CheckReport("Unnamed FSM", (error,))
    try:
        data = expand_if_template(data, options)
    except (
        ValueError
    ) as expansion_error:  # ExpansionError: the template does not expand
        failed = CheckFinding(
            "error", "structure", "", f"Template expansion failed: {expansion_error}"
        )
        return CheckReport(str(data.get("name", "Unnamed FSM")), (failed,))
    findings: list[CheckFinding] = []
    definition: FSMDefinition | None = None
    try:
        validator = FSMValidator(data)
        verdict = validator.validate()
        definition = validator._definition
        name, info = verdict.fsm_name, tuple(verdict.info)
        # every error, then every warning, each group in the order it was found
        raw = sorted(verdict._findings, key=lambda f: f.severity != "error")
    except Exception as e:  # a hostile shape: the validator reports it, never raises
        name, info = str(data.get("name", "Unnamed FSM")), ()
        raw = [_Finding("error", "", None, f"Error validating FSM: {e!s}")]
    if definition is None:  # the validator's schema stage loads it, when it loads
        try:
            definition = FSMDefinition(**data)
        except (
            Exception
        ):  # ValidationError, TypeError, RecursionError: the loader's refusal
            if not any(f.severity == "error" for f in raw):
                refusal = "the definition does not load as an FSMDefinition"
                raw.append(_Finding("error", "", None, refusal))
    extra: list[CheckFinding] = []
    if definition is not None:
        flow = [
            *analyze_data_flow(definition, inputs=inputs),
            *analyze_liveness(definition, inputs=inputs),
        ]
        extra = [
            CheckFinding(
                "error" if f.code in _FLOW_ERRORS else "warning",
                f.code,
                f.state,
                f.message,
            )
            for f in flow
        ]
        extra += _rules(definition.states)
        extra += _pass_through(definition, inputs)
        extra += _narration(definition)
        extra += _redundant_gates(definition)
        extra += unused_role_findings(definition)
        extra += team_findings(definition)
        if facts is not None:
            extra += catalog_findings(definition, facts)
    hollow = {f.state for f in extra if f.code == "hollow-state"}
    for f in raw:
        state = _state_of(f)
        if f.code == NO_GATING_EDGE and state in hollow:
            continue  # the same defect, said once by `hollow-state`
        if f.code and f.code != NO_GATING_EDGE:
            code = f.code
        else:
            code = "structure" if f.severity == "error" else "validator-warning"
        findings.append(CheckFinding(f.severity, code, state, f.message))
    return CheckReport(name, (*findings, *extra), info)


def _body_findings(
    envelope: Any, definition: FSMDefinition | None, facts: Any
) -> list[CheckFinding]:
    """The team rules and, given ``facts``, the catalog rules over the FSM body of an envelope.

    ``[]`` for a body that is no mapping or (a pattern template) does not load as an FSM.
    """
    from .roles import catalog_findings
    from .team import team_findings

    if definition is None:
        body = getattr(getattr(envelope, "body", None), "fsm", None)
        if not isinstance(body, dict):
            return []
        try:
            definition = FSMDefinition(**body)
        except Exception:  # a template with holes or variables: nothing to judge
            return []
    found = team_findings(definition)
    if facts is not None:
        found += catalog_findings(definition, facts)
    return found


# The one check of an executable document is `load_executable` as a `CheckReport`; never add a second validity rule beside it.
def check_executable(
    doc: Any,
    *,
    allow: Mapping[str, Collection[str]] | None = None,
    bases: Any = None,
    resolver: Callable[[str, str], bool] | None = None,
    origin: str = "model",
    catalog: Any = None,
) -> CheckReport:
    """``load_executable`` as one ``CheckReport``.

    ``allow``, ``bases``, ``resolver`` and ``origin`` are its arguments; the default
    ``origin="model"`` applies V7, and a preset needs ``bases``. One finding per
    verdict line: ``code`` is the load step (``schema``, ``body``, ``variables``,
    ``inputs``, ``contract``, ``names``, ``model``) and ``state`` is ``""``.

    An envelope whose FSM body loads also gets the team rules and, given a
    ``catalog``, the role catalog rules over that body; no other rule of
    ``check_fsm`` runs here. Never raises for a bad document; a MALFORMED
    ``catalog`` raises ``ValueError`` first.
    """
    from .executable import _load_executable
    from .roles import read_facts

    facts = read_facts(catalog) if catalog is not None else None
    envelope, result, definition = _load_executable(
        doc, origin=origin, allow=allow, bases=bases, resolver=resolver
    )
    found = [
        CheckFinding(f.severity, f.code, "", f.message)
        for f in sorted(result._findings, key=lambda f: f.severity != "error")
    ]
    if envelope is not None and not result.errors:
        found += _body_findings(envelope, definition, facts)
    return CheckReport(result.fsm_name, tuple(found), tuple(result.info))
