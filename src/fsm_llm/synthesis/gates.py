"""
Synthesis gates: G1 to G5 and G6a composed into one report, and stored-form checks.

G1 loads the compile as an ``FSMDefinition``, G2 is ``FSMValidator``, G3 and G4
are ``fsm_llm.core.verify.flow``, G5 is ``policy.check_policy`` and G6a is the
dead-edge dry run of ``dryrun``. Every finding
becomes one ``GateFinding`` (converted, no shared base class). Nothing here
raises on a hostile compile, logs or does I/O.

# DECISION plan-2026-11-10T194139-2cefeb61/D-027
# Order is fixed. G1 and G2 first (G2 only when G1 loaded: its stage 0 repeats
# the loader's errors), then G3, G4, G6a and G5 together on the RAW compile, so one
# repair message lists everything and a G1 failure runs no typed analysis. Only
# after all pass is the abort injected, and then only G1 and G2 re-run on it.
# Do NOT run G3 or G4 on the injected form (the abort edge would read as a
# path), do NOT stop at the first failing gate (the repair loop would need one
# round per gate), and do NOT make G2 stricter than the loader.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from fsm_llm.constants import ALLOWED_JSONLOGIC_OPERATIONS, SAFE_TEXT_CHARS
from fsm_llm.core.definitions import FSMDefinition, logic_has_extra_negation_operands
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.flow import analyze_data_flow, analyze_liveness
from fsm_llm.okf import capped_line
from fsm_llm.text import safe_text

from .constants import GATE_SIMULATION
from .dryrun import analyze_dryrun
from .exceptions import SynthesisError
from .policy import SynthesisPolicy, check_policy, inject_abort, strip_abort

GATES = ("G1", "G2", "G3", "G4", "G5", "G6a")


def simulated(gates_passed: object) -> bool:
    """Whether a record's ``gates_passed`` lists G6b: the one rule ``obtain`` and
    ``runnable_reason`` share for ``require_simulation`` (D-062). Never raises."""
    return isinstance(gates_passed, list) and GATE_SIMULATION in gates_passed


#: Schema findings kept per compile, and characters kept of each.
_MAX_SCHEMA_FINDINGS = 20
_MESSAGE_CHARS = SAFE_TEXT_CHARS


@dataclass(frozen=True)
class GateFinding:
    """One defect of one gate: ``gate`` is G1 to G5, G6a or G6b, ``code`` the
    defect, ``state`` the state id it sits at (``""`` for the document). ``state`` and
    ``message`` may quote model-authored text: ``repair_text`` is the only way
    they reach a prompt."""

    gate: str
    code: str
    state: str
    message: str


@dataclass(frozen=True)
class GateReport:
    """The verdict of ``run_gates`` or ``verify_stored``.

    ``findings`` is empty on a pass. ``skipped`` names gates that did not run
    because an earlier one failed. On a pass ``definition`` is the loaded
    abort-injected procedure and ``injected`` the same as a plain dict; both
    are ``None`` otherwise.
    """

    findings: tuple[GateFinding, ...] = ()
    definition: FSMDefinition | None = None
    injected: dict[str, Any] | None = None
    skipped: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.findings

    @property
    def verdicts(self) -> dict[str, str]:
        """Each gate: ``"fail"``, ``"skipped"`` or ``"pass"``."""
        failed = {f.gate for f in self.findings}
        return {
            g: "fail" if g in failed else "skipped" if g in self.skipped else "pass"
            for g in GATES
        }

    def repair_text(self, cap: int = 2000) -> str:
        """The failures as text for a repair turn: one line per finding,
        ``G3 undeclared-read [state]: message``, at most ``cap`` characters,
        then ``and K more``. Control-stripped, one line each, and ``[ ] < >``
        defanged, so a quoted model-authored name cannot spell a fence or tag.
        A G4 ``cycle-no-exit`` at a state G3 already reported as
        ``undeclared-read`` and a G6a ``edge-unfireable`` at a state G4 already
        reported as ``shadowed-edge`` are left out (the same cause);
        ``findings`` keeps both.
        """

        def at(gate: str, code: str) -> set[str]:
            return {f.state for f in self.findings if (f.gate, f.code) == (gate, code)}

        covered = {
            ("G4", "cycle-no-exit"): at("G3", "undeclared-read"),
            ("G6a", "edge-unfireable"): at("G4", "shadowed-edge"),
        }
        shown = [
            f for f in self.findings if f.state not in covered.get((f.gate, f.code), ())
        ]

        lines: list[str] = []
        used = 0
        noted: set[tuple[str, str]] = set()
        for i, f in enumerate(shown):
            line = f"{f.gate} {safe_text(f.code)} [{safe_text(f.state)}]: {_message(f)}"
            key = (f.gate, f.code)
            if key in _NOTES and key not in noted:
                line = f"{line} {_NOTES[key]}"
                noted.add(key)
            if used + len(line) + 1 > cap - 30:  # room for the "and K more" line
                lines.append(f"and {len(shown) - i} more")
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)[:cap]


# DECISION plan-2026-11-10T194139-2cefeb61/D-099
# The loader's unknown-operator message ends with the allow-list, and `safe_text`
# turned its `<` and `>` into look-alike characters that the model then wrote
# (live: `{"\u2039": ...}`). The list is the loader's own constant, not model text,
# so it is cut from the message BEFORE the defang and re-added AFTER it as plain
# ASCII. Do NOT defang the note, do NOT keep the loader's tail (cut mid-list by the
# 300 character cap anyway), do NOT hand-copy the list, and do NOT key on the
# `Allowed: [` tail alone (another loader message ends the same way).
#: The loader's own phrase (core/definitions/fsm.py); a test over a real message pins it.
_OPERATOR_FINDING = "Unsupported JsonLogic operator"
_ALLOWED_TAIL = "Allowed: ["

# DECISION plan-2026-11-10T194139-2cefeb61/D-104
# The G3 `unresolvable-read` finding says a key is read by a computed name and not
# what to write, so a model that nests `{"var": ...}` inside `missing` repeated it
# four rounds running (live). The fixed note below names the plain-string shape.
# Do NOT defang it (the defang turns its `[ ]` into `( )`), do NOT edit
# `core/verify/flow.py` for it, and do NOT put a task word in it.
_KEY_NAME_NOTE = (
    'Write {"var": "k"} and {"missing": ["k"]} with plain key-name strings, '
    'never a nested expression such as {"missing": [{"var": "k"}]}.'
)


# DECISION plan-2026-11-10T194139-2cefeb61/D-108
# The G6a `edge-unfireable` finding says no value lets an edge fire and not why, so a
# model that read `missing` as "present" rewrote the same dead edge four rounds running
# (live, s2 y2). One fixed ASCII note, added to the FIRST such finding only (the cap is
# shared). Do NOT defang it, do NOT repeat it per finding, do NOT put a task word in it.
_MISSING_NOTE = (
    'In logic, {"missing": ["k"]} is true only when k is ABSENT, so it never means '
    "present and an and of it with a test of k cannot pass. To need a key present "
    "use requires_context_keys."
)

# DECISION plan-2026-11-10T194139-2cefeb61/D-109
# A G6b `happy-path-failing` on a key whose extraction text lists allowed values and
# whose edge has no value gate means the check can only feed the filler, which the text
# refuses (live, s2 smoke r4, two rounds running). The note says what to add. Same
# rules as D-108: fixed ASCII, first such line only, no task word, gates unchanged.
_VALUE_GATE_NOTE = (
    "A key that is chosen from a list of allowed values is only simulated with a "
    'real value when its edge has logic {"in": [{"var": "k"}, ["a", "b"]]} over '
    "those values; add that logic to the edge that needs the key."
)
_NOTES = {
    ("G6a", "edge-unfireable"): _MISSING_NOTE,
    ("G6b", "happy-path-failing"): _VALUE_GATE_NOTE,
}


def _message(f: GateFinding) -> str:
    """The text of ``f.message`` in a repair line: ``safe_text``, except that a
    G1 unknown-operator finding is cut before its ``Allowed: [...]`` tail and
    ends with a fixed ASCII note naming every operator of the loader's
    ``ALLOWED_JSONLOGIC_OPERATIONS`` (sorted, comma and space joined, so ``<``
    never touches a letter), and a G3 ``unresolvable-read`` finding ends with
    ``_KEY_NAME_NOTE``. The model-authored parts stay defanged and capped; a
    note is never defanged. Never raises."""
    if (f.gate, f.code) == ("G3", "unresolvable-read"):
        return f"{safe_text(f.message)} {_KEY_NAME_NOTE}"
    if f.gate != "G1" or _OPERATOR_FINDING not in f.message:
        return safe_text(f.message)
    head = f.message.rsplit(_ALLOWED_TAIL, 1)[0]
    names = ", ".join(sorted(ALLOWED_JSONLOGIC_OPERATIONS))
    return f"{safe_text(head.rstrip())} Allowed: {names}."


def _load(data: Any) -> tuple[FSMDefinition | None, list[GateFinding]]:
    """G1: the typed load, the same one ``API`` does."""
    try:
        return FSMDefinition(**data), []
    except ValidationError as e:
        rows = e.errors(include_url=False, include_input=False, include_context=False)
        found = []
        for row in rows[:_MAX_SCHEMA_FINDINGS]:
            loc = row["loc"]
            sid = str(loc[1]) if len(loc) > 1 and loc[0] == "states" else ""
            where = ".".join(str(p) for p in loc) or "document"
            found.append(
                GateFinding(
                    "G1",
                    row["type"],
                    capped_line(sid, 60),
                    capped_line(f"{where}: {row['msg']}", _MESSAGE_CHARS),
                )
            )
        return None, found
    except (TypeError, ValueError, RecursionError) as e:
        text = f"the compile cannot be loaded ({type(e).__name__})"
        return None, [GateFinding("G1", "not-loadable", "", text)]


def _structure(data: dict[str, Any]) -> list[GateFinding]:
    """G2: the validator's errors; its warnings never fail a compile."""
    errors = FSMValidator(data).validate().errors
    return [
        GateFinding("G2", "structure", "", capped_line(m, _MESSAGE_CHARS))
        for m in errors
    ]


# DECISION plan-2026-11-28T175224-276ef57a/D-036
# `{"!": [a, b]}` is `not a`, and G6a's search found a witness for such an edge in a falsy
# value (0, False) of `a`, so a wrong edge passed (live, 9b). Refuse it by syntax: do NOT
# teach the dry-run fragment `!` or widen it.
def _negation_operands(definition: FSMDefinition) -> list[GateFinding]:
    """G6a ``negation-operands``: an edge whose logic gives ``!`` or ``!!`` two operands."""
    return [
        GateFinding(
            "G6a",
            "negation-operands",
            sid,
            f"edge '{sid}' -> '{e.target_state}' gives '!' or '!!' more than one operand "
            "('!' reads only the first operand, '!!' is always false with more than one "
            "operand): use one operand, or 'and' or 'or'",
        )
        for sid, state in definition.states.items()
        for e in state.transitions or []
        if any(logic_has_extra_negation_operands(c.logic) for c in e.conditions or [])
    ]


def run_gates(
    data: Any,
    policy: SynthesisPolicy,
    *,
    inputs: Iterable[str] = (),
    return_keys: Iterable[str] = (),
) -> GateReport:
    """Run G1 to G5 and G6a on a raw compile and, on a pass, inject the abort path.

    Interface contract (callers: the compiler's repair loop, the library path,
    the executor via ``verify_stored``):
        data: the compile as parsed, any shape (never mutated). ``inputs`` are
        the key names the driver provides, ``return_keys`` the keys the
        procedure must hand back (G3 requires each guaranteed). Returns a
        ``GateReport``: every failure of G1 to G6a together (G2 to G4 and
        G6a are skipped when G1 fails), or, when all pass, the injected definition
        re-checked by G1 and G2. Never raises.
    """
    inputs, return_keys = tuple(inputs), tuple(return_keys)
    findings: list[GateFinding] = []
    skipped: tuple[str, ...] = ()
    definition, found = _load(data)
    findings += found
    if definition is None:
        skipped = ("G2", "G3", "G4", "G6a")
    else:
        findings += _structure(data)
        findings += [
            GateFinding("G3", f.code, f.state, f.message)
            for f in analyze_data_flow(
                definition, inputs=inputs, return_keys=return_keys
            )
        ]
        findings += [
            GateFinding("G4", f.code, f.state, f.message)
            for f in analyze_liveness(
                definition, inputs=inputs, max_turns=policy.max_turns
            )
        ]
        findings += [
            GateFinding("G6a", f.code, f.state, f.message)
            for f in analyze_dryrun(definition, inputs=inputs)
        ]
        findings += _negation_operands(definition)
    findings += [
        GateFinding("G5", f.code, f.state, f.message)
        for f in check_policy(data, policy)
    ]
    if findings:
        return GateReport(tuple(findings), skipped=skipped)
    try:
        injected = inject_abort(data)
    except SynthesisError:  # G5 passed but the shape is not injectable
        text = "the abort path cannot be added to this compile"
        return GateReport((GateFinding("G5", "abort-not-injectable", "", text),))
    loaded, again = _load(injected)
    if loaded is not None:
        again = _structure(injected)
    if again:
        return GateReport(tuple(again))
    return GateReport(definition=loaded, injected=injected)


def verify_stored(
    definition: FSMDefinition | dict[str, Any],
    policy: SynthesisPolicy,
    *,
    inputs: Iterable[str] = (),
    return_keys: Iterable[str] = (),
) -> GateReport:
    """Re-verify a stored, abort-injected procedure before it runs.

    Interface contract (callers: the library path, the executor, the tools):
        definition: the stored form, a dict or the loaded ``FSMDefinition``
        (dumped with ``exclude_defaults``, the library's canonical form); any
        other value is not canonical.
        ``inputs`` are the signature's required inputs. The abort path is
        stripped (``G5 stored-not-canonical`` when it is not exactly the
        canonical one), G1 to G6a run on the stripped form (a stored dead edge
        is refused), and its re-injection must equal the stored dict
        (``G5 stored-abort-mismatch``). Returns the
        report of ``run_gates`` on a pass; never raises.
    """
    stored = (
        definition.model_dump(exclude_defaults=True)
        if isinstance(definition, BaseModel)
        else definition
    )
    stripped = strip_abort(stored)
    if stripped is None:
        text = "the stored procedure is not the canonical abort-injected form"
        return GateReport(
            (GateFinding("G5", "stored-not-canonical", "", text),),
            skipped=("G1", "G2", "G3", "G4", "G6a"),
        )
    report = run_gates(stripped, policy, inputs=inputs, return_keys=return_keys)
    if report.passed and report.injected != stored:
        text = "the stored procedure differs from its own re-injected form"
        return GateReport((GateFinding("G5", "stored-abort-mismatch", "", text),))
    return report
