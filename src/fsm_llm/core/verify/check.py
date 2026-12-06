"""``check_fsm``: the one real check of an FSM definition, composed from the parts that exist.

Layer ``core`` (plan 276ef57a, step 2). Three consumers need the same answer to "is this FSM
sound": the meta-builder judge and its repair loop, the library save and the monitor validate
route. The answer composes the loader (``FSMDefinition``), ``FSMValidator``, the data-flow and
liveness analyses of ``flow`` and three model-free rules of this module. ``FSMValidator.validate()``
stays what it was (never stricter than the loader) and ``fsm-llm-validate`` is unchanged.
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
from fsm_llm.text import safe_text

from .flow import _guaranteed, _proven, analyze_data_flow, analyze_liveness
from .validator import FSMValidator

# DECISION plan-2026-11-28T175224-276ef57a/D-004: the codes below are errors, every other
# finding a warning, and `_NOT_REPAIRED` ones are shown and never sent back to the model. Do NOT
# repair `ungated-key` (the engine extracts the keys of the outgoing edges: a round is wasted)
# and do NOT put these checks inside `FSMValidator.validate()` (never stricter than the loader).
# Flow defects that make an FSM wrong (an edge that cannot fire, a loop with no way out, a
# gate on a key nothing collects). The other flow codes are warnings.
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
# A warning that is shown and never asked of the model again (a long path is a design note;
# a required key that no edge gates on is not a defect: the engine extracts the keys of the
# outgoing edges, and a model keeps its design, so a round on it is spent for nothing; a
# narration state is a note, see `_narration`).
_NOT_REPAIRED = frozenset(
    {"path-exceeds-budget", "ungated-key", "narration-state", "role-taint"}
)
_UNGATED_KEY = "that no transition condition gates on"
# The codes the validator itself gives (the rest are flow and rule findings of this module).
_VALIDATOR_CODES = frozenset(
    {"schema", "structure", "validator-warning", "ungated-key"}
)
_PASSES_FIRST = "so it passes on the first message"
# What the message and the fix of one repair line each keep (the whole line was cut at 300, so a
# long state id in the message used to eat the fix: plan fbd481b2 step 8.1).
_REPAIR_PART_CHARS = 300
# The longest repair line ``repair_text`` can write: the code and the state (each kept to the
# default 300 of ``safe_text``), the message and the fix (``_REPAIR_PART_CHARS`` each) and the
# 8 characters of ``" [", "]: ", " (", ")"``. A reader that sanitises a line again
# (``meta_prompts.repair_message``) caps it at this, so it cannot cut what ``repair_text`` kept.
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
# The validator's own wording of the hollow shape (structure.py); `hollow-state` replaces it.
_VALIDATOR_HOLLOW = "no transitions with conditions requiring these keys"


def with_fix(message: str) -> str:
    """``message`` plus, for a core message that names the defect and not the fix, how to fix
    it in parentheses; any other message unchanged. Used by ``CheckReport.repair_text`` and by
    the meta-builder for the loader errors of its own assembly. Never raises."""
    for needle, fix in _FIXES:
        if needle in message:
            return f"{message} ({fix})"
    return message


@dataclass(frozen=True)
class CheckFinding:
    """One defect: ``severity`` is ``error`` or ``warning``, ``code`` the defect,
    ``state`` the state id it sits at (``""`` for the document), ``message`` one sentence.
    ``fix`` is the repair instruction of a finding that computes its own (``""`` otherwise:
    ``with_fix`` then adds the static one). ``state``, ``message`` and ``fix`` may quote
    model-authored text: ``CheckReport.repair_text`` is the only way they should reach a prompt.
    ``role`` and ``subject`` are set only by the catalog errors of ``core.verify.roles`` (the
    role the finding is about and the connection, approval or tool name it found missing); they
    are plain data for the engine's refusal of the same defect and are never shown or dumped."""

    severity: Literal["error", "warning"]
    code: str
    state: str
    message: str
    fix: str = ""
    role: str = ""
    subject: str = ""


@dataclass(frozen=True)
class CheckReport:
    """The verdict of ``check_fsm``: ``findings`` in order (validator, flow, rules), the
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
        """The errors of the loader and the validator only, not the flow defects: what a
        hand-written FSM must clear to be stored (``core.fsm_library``)."""
        # DECISION plan-2026-11-28T175224-276ef57a/D-018: this, not `is_valid`, is the save gate, the list badge and
        # the validate route's `is_valid`. Do NOT refuse on a flow error (10 of 14 shipped FSMs).
        return [
            f.message
            for f in self.findings
            if f.severity == "error" and f.code not in _FLOW_ERRORS
        ]

    @property
    def is_valid(self) -> bool:
        """No error: warnings never make an FSM invalid."""
        return not self.errors

    @property
    def needs_repair(self) -> bool:
        """An error or a warning worth asking the model to fix (not a path-length note)."""
        return bool(self._repairable())

    def as_dict(self) -> dict[str, Any]:
        """The ``fsm-llm-validate`` JSON shape: ``fsm_name, is_valid, errors, warnings, info``.
        Equal to the validator's own ``as_dict()`` when no flow or rule finding is added."""
        return {
            "fsm_name": self.fsm_name,
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "info": list(self.info),
        }

    def as_verdict(self) -> dict[str, Any]:
        """The shape of ``as_dict`` with ``fsm-llm-validate``'s verdict: ``is_valid`` and
        ``errors`` are ``load_errors``; ``warnings`` the validator's, then every flow and rule
        finding's message (never flipping ``is_valid``); ``check`` lists those findings."""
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
                    if f.severity == "warning" or f.code in _FLOW_ERRORS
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
        """The repairable findings as text for a repair turn: one line each,
        ``CODE [state]: message (fix)``, at most ``cap`` characters, then ``and K more``.
        Control-stripped, one line each, ``[ ] < >`` defanged, so a quoted model-authored
        name cannot spell a fence or tag. The message and the fix are each kept to
        ``_REPAIR_PART_CHARS``, so a long state name in the message can never cut the fix away.
        Never raises."""
        shown = self._repairable()
        lines: list[str] = []
        used = 0
        seen: set[str] = set()
        for i, f in enumerate(shown):
            fixed = (
                f"{safe_text(f.message, _REPAIR_PART_CHARS)} "
                f"({safe_text(f.fix, _REPAIR_PART_CHARS)})"
                if f.fix
                else safe_text(with_fix(f.message))
            )
            line = f"{safe_text(f.code)} [{safe_text(f.state)}]: {fixed}"
            if line in seen:
                continue  # the same finding, said twice
            seen.add(line)
            if used + len(line) + 1 > cap - 30:  # room for the "and K more" line
                lines.append(f"and {len(shown) - i} more")
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)[:cap]


def _gated(edge: Transition) -> bool:
    """True when a condition of ``edge`` reads a key (a gate); a bare description is no gate."""
    return any(
        c.logic is not None or c.requires_context_keys for c in edge.conditions or []
    )


def _router(state: State) -> bool:
    """A state with no extraction whose every edge tests a value: silent by design."""
    reads = (
        state.extraction_instructions,
        state.required_context_keys,
        state.field_extractions,
        state.classification_extractions,
    )
    tests = [
        any(c.logic is not None for c in e.conditions or []) for e in state.transitions
    ]
    return bool(tests) and all(tests) and not any(reads)


def _rules(states: dict[str, State]) -> list[CheckFinding]:
    """The model-free rules, over conversation states only (the other kinds do not reply
    or extract the way these rules assume)."""
    found: list[CheckFinding] = []
    for sid, state in states.items():
        if kind_of(state).name != "conversation":
            continue
        edges = state.transitions or []
        if state.required_context_keys and edges and not any(map(_gated, edges)):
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
        if not (state.response_instructions or "").strip() and not _router(state):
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
    """The keys ``edge`` waits for when every condition is a bare existence gate (keys, no
    ``logic``); empty for an unconditional edge or one that tests a value."""
    keys: set[str] = set()
    for c in edge.conditions or []:
        if c.logic is not None or not c.requires_context_keys:
            return set()
        keys.update(c.requires_context_keys)
    return keys


def _delete_and_redirect(states: dict[str, State], sid: str) -> str:
    """The one structural fix of a pass-through state ``sid``: delete it and redirect the edge
    into it (a gate shifted one question ahead is not a fix, so none is offered). Names the
    predecessor and the successor when each is unique, else the generic form."""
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
    """``pass-through-gate``: a conversation state, not the first, whose every edge waits
    only for keys that the edges into it ALREADY GATED ON along every path (``flow``'s
    guaranteed set: a key a state merely declares in ``required_context_keys``, or one an
    unconditional edge passed over, is not collected), so the gate is open on entry and the
    state cannot wait for the user. Existence gates only: a value test may still fail, so the
    state may wait; an unconditional edge is another rule."""
    states, given = definition.states, _guaranteed(definition, frozenset(inputs))
    found: list[CheckFinding] = []
    for sid, state in states.items():
        if sid == definition.initial_state or sid not in given:
            continue
        waits = [_waits_for(e) for e in state.transitions or []]
        if kind_of(state).name != "conversation" or not (waits and all(waits)):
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


# DECISION plan-2026-12-02T201646-fbd481b2/D-002
# `narration-state` is a WARNING that is never repaired (`_NOT_REPAIRED`, shown as `info` by the
# design chat) and lives here, in `check_fsm`, only. Do NOT make it an error (a story that moves on
# is legal and `--strict` already fails every warning), do NOT send it to a repair round (a model
# that keeps its design would waste the round), do NOT move it into `FSMValidator.validate()` (never
# stricter than the loader), and do NOT widen it to every open edge (29% of the examples corpus:
# a greeting that asks and then moves on is fine). The hits over `examples/` are pinned by
# `TestNarrationStateCorpus` in tests/test_fsm_llm/test_check_fsm.py.
def _narration(definition: FSMDefinition) -> list[CheckFinding]:
    """``narration-state``: a conversation state, not the first, that only narrates and whose
    winning edge is open, so it moves on at the user's next message whatever that says.

    The winning edge is open when the edges with no gate name exactly one target at their lowest
    priority ``P``, that target is not the state itself and no gated edge at ``P`` names another
    target (a gated tie, a self-loop or an open tie is a state that can stay or ask the
    classifier). The state only narrates when its ``response_instructions`` hold no ``?`` and no
    whole word ``ask`` and it declares no extraction of any kind; a state with no
    ``response_instructions`` at all is ``silent-state``'s and is skipped. Static: no condition is
    evaluated. The rule is the one of ``findings/fsm-runtime-interactivity.md`` (4), rule D."""
    found: list[CheckFinding] = []
    for sid, state in definition.states.items():
        edges = state.transitions or []
        if sid == definition.initial_state or not edges:
            continue
        if kind_of(state).name != "conversation":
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
        reply = state.response_instructions or ""
        if not reply.strip():
            continue  # a state that says nothing is `silent-state`, said once
        if "?" in reply or _ASK_WORD.search(reply):
            continue
        if (
            state.extraction_instructions
            or state.required_context_keys
            or state.field_extractions
            or state.classification_extractions
        ):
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


# DECISION plan-2026-12-02T201646-fbd481b2/D-008
# `redundant-gate` is a WARNING that is repaired (the fix is one `remove_transition` of the open
# edge) and lives in `check_fsm` only. It says a gate decides nothing: the state also has an open
# edge to the SAME target that is reached whenever the gate fails (the owner's hold-a-state edit
# added the gated edge and left the old open one, so the state still moved on at every message).
# Do NOT widen it to edges to different targets (a gated edge with an open fallback elsewhere is
# the normal shape), do NOT report it when another edge can win between the two (the gate then
# matters), do NOT report an open edge that an earlier open edge shadows (`shadowed-edge` says
# it), and do NOT move it into `FSMValidator.validate()`. The hits over `examples/` are pinned by
# `TestRedundantGateCorpus` in tests/test_fsm_llm/test_check_fsm.py.
def _redundant_gates(definition: FSMDefinition) -> list[CheckFinding]:
    """``redundant-gate``: a conversation state with an edge that has a gate and an edge that
    has none, to the same target, where the open edge is tried at the same priority as the gate
    or after it and nothing else can win in between, so the state goes to that target whether
    the gate holds or not.

    Per state and target: let ``P_o`` be the lowest priority number of the open edges to the
    target and ``P_g`` that of a gated edge to it with ``P_g <= P_o`` (a gated edge tried after
    the open one is ``shadowed-edge``'s). The gate is redundant when no edge to ANOTHER target
    is open at ``P_o`` or lower (it would win, and the open edge is never reached) and none is
    gated at a priority from ``P_g`` to ``P_o`` (it could win the turn the gate fails, so the gate
    matters). Static: no condition is evaluated."""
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
                    # part that matters (plan fbd481b2 step 8.1)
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

    Interface contract (callers: the meta-builder judge, the library save, the monitor
    validate route):
        data: any value, never mutated. ``inputs``: key names the driver provides at the
        initial state. Returns a ``CheckReport``. Errors: a loader or validator error, an
        FSM that does not load, a flow defect of ``_FLOW_ERRORS`` (data-flow and liveness).
        Warnings: validator warnings, ``bulk-extraction``, ``path-exceeds-budget`` and the
        rules ``hollow-state`` (a state declares required_context_keys and every edge out of
        it is unconditional), ``silent-state`` (no response_instructions; a router that
        extracts nothing and tests a value on every edge is exempt), ``negation-operands``
        (``!`` or ``!!`` with more than one operand: ``!`` reads only the first, ``!!`` is
        always false) and
        ``pass-through-gate`` (every edge out of a non-initial state waits only for keys
        that every path into it already collected) and ``narration-state`` (a non-initial
        state that only narrates, no ``?`` or word "ask" and no extraction, whose winning
        edge has no gate, so it moves on at the user's next message; a note: never repaired,
        never an error, never in ``FSMValidator.validate()``) and ``redundant-gate`` (a state with an
        edge that has a condition and another edge to the SAME target that has none, nothing able
        to win between them: the state goes there whether or not the condition holds) and
        ``unused-role`` (an entry of ``roles`` that no state names with ``role``: a repairable
        warning of ``roles.py``, only for a definition that declares roles). A gate on
        ``exists`` is a gate. The flow and rule findings run only on a definition that
        loads.

        ``catalog``: ``None`` (the default) judges nothing about the host, so a report is
        byte for byte what it was before the argument existed. A host ``RoleCatalog`` (or any
        object with ``facts()``, such as the names-only ``roles.RoleFacts`` of the monitor and
        the builders, or a plain mapping of the frozen facts shape) adds the role
        catalog rules of ``roles.py`` for a definition that declares roles: the errors
        ``role-connection-unknown``, ``role-tool-unknown``, ``role-approval-unknown`` and
        ``role-flagged-tool-no-approval`` and the warnings ``role-side-effect-unapproved`` and
        ``role-taint`` (a note, never repaired). A definition with no roles is reported the
        same with or without a catalog.

        ``options``: the template options (only for a template document, one with a top-level
        ``template`` header: it is EXPANDED first, so the report judges the definition that
        runs, ``core/definitions/expand.py``; a failed expansion is one ``structure`` error
        finding that starts with "Template expansion failed"). A document with no header is
        checked exactly as before.

        Never raises for a document; a MALFORMED ``catalog`` (a host bug) raises
        ``ValueError`` before anything is checked.
    """
    # lazy: `roles.py` takes `CheckFinding` from this module, so the import cannot sit at the top
    from .roles import catalog_findings, read_facts, unused_role_findings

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
    try:
        verdict = FSMValidator(data).validate()
        name, info = verdict.fsm_name, tuple(verdict.info)
        raw = [("error", m) for m in verdict.errors]
        raw += [("warning", m) for m in verdict.warnings]
    except Exception as e:  # a hostile shape: the validator reports it, never raises
        name, info = str(data.get("name", "Unnamed FSM")), ()
        raw = [("error", f"Error validating FSM: {e!s}")]
    try:
        definition: FSMDefinition | None = FSMDefinition(**data)
    except (
        Exception
    ):  # ValidationError, TypeError, RecursionError: the loader's refusal
        definition = None
        if not any(severity == "error" for severity, _ in raw):
            raw.append(("error", "the definition does not load as an FSMDefinition"))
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
        if facts is not None:
            extra += catalog_findings(definition, facts)
    hollow = {f.state for f in extra if f.code == "hollow-state"}
    for severity, message in raw:
        match = _STATE_IN_MESSAGE.search(message)
        state = match.group(1) if match else ""
        if state in hollow and _VALIDATOR_HOLLOW in message:
            continue  # the same defect, said once by `hollow-state`
        code = (
            "schema"
            if message.startswith("Schema")
            else "structure"
            if severity == "error"
            else "ungated-key"
            if _UNGATED_KEY in message
            else "validator-warning"
        )
        findings.append(CheckFinding(severity, code, state, message))  # type: ignore[arg-type]
    return CheckReport(name, (*findings, *extra), info)


_TAG_LINE = re.compile(r"\[(\w+)\] (.*)", re.DOTALL)


def _catalog_body_findings(
    envelope: Any, facts: Any, rules: Callable[[Any, Any], list[CheckFinding]]
) -> list[CheckFinding]:
    """The catalog rules over the FSM body of a loaded envelope: ``[]`` for a workflow, a body
    that is not a mapping and a body (a pattern template) that does not load as an FSM."""
    body = getattr(getattr(envelope, "body", None), "fsm", None)
    if not isinstance(body, dict) or not body.get("roles"):
        return []
    try:
        definition = FSMDefinition(**body)
    except Exception:  # a template with holes or variables: nothing to judge
        return []
    return rules(definition, facts)


# DECISION plan-2026-11-28T175224-276ef57a/D-037
# One check for a model's document (a save, `fsm-llm-meta`, the repair loop) and for a saved file
# (the library list): `load_executable` as a `CheckReport`, plus V2 of a kind whose structure only
# its adapter can build, INJECTED as `adapter=` (core cannot import `workflows`: the entry points
# pass `engine.executables.namespaces.adapter_problems`, D-078), so `valid` means "the registry
# loads it". Do NOT add a second validity rule beside this one, do NOT import an adapter here, and
# do NOT drop `adapter=` at a save or a list (a document the registry refuses was listed valid).
def check_executable(
    doc: Any,
    *,
    allow: Mapping[str, Collection[str]] | None = None,
    bases: Any = None,
    resolver: Callable[[str, str], bool] | None = None,
    origin: str = "model",
    adapter: Callable[[Any], Iterable[str]] | None = None,
    catalog: Any = None,
) -> CheckReport:
    """``load_executable`` as one ``CheckReport`` (callers: ``core.executable_library``, the repair loop).

    ``allow``, ``bases``, ``resolver`` and ``origin`` are its arguments (``origin="model"`` applies
    V7; a preset needs ``bases`` and a resolver). One finding per verdict line: ``code`` is the load
    step (``schema``, ``body``, ``variables``, ``inputs``, ``contract``, ``names``, ``model``),
    ``state`` is ``""``; ``repair_text`` is the text ``check_fsm`` gives. ``adapter`` is V2 of a
    kind whose structure only its adapter builds (a workflow's step classes; core cannot import
    them): ``adapter(envelope)`` gives the lines the registry would refuse the loaded envelope with,
    each one a ``structure`` error, so ``is_valid`` is "the registry loads it". ``catalog`` is the
    one of ``check_fsm`` (``None`` changes nothing): given one, an envelope whose FSM body loads
    and declares ``roles`` also gets the role catalog rules of ``roles.py`` over that body, each
    finding with its own code (``role-...``) and ``state``. The ``unused-role`` rule is not run
    here, as no other rule of ``check_fsm`` is. A pattern body that is a template (it does not
    load as an FSM) and a workflow have no roles to judge. Never raises for a bad document, but a
    MALFORMED ``catalog`` (a host bug) raises ``ValueError`` first; lazy: the load sequence is
    imported inside the call.
    """
    from .executable import load_executable
    from .roles import catalog_findings, read_facts

    facts = read_facts(catalog) if catalog is not None else None
    envelope, result = load_executable(
        doc, origin=origin, allow=allow, bases=bases, resolver=resolver
    )
    found = []
    for severity, lines in (("error", result.errors), ("warning", result.warnings)):
        for line in lines:
            tag = _TAG_LINE.fullmatch(line)
            found.append(
                CheckFinding(
                    severity,  # type: ignore[arg-type]
                    tag[1] if tag else "schema",
                    "",
                    tag[2] if tag else line,
                )
            )
    if facts is not None and envelope is not None and not result.errors:
        found += _catalog_body_findings(envelope, facts, catalog_findings)
    if adapter is not None and envelope is not None and not result.errors:
        found += [
            CheckFinding("error", "structure", "", str(line)[:300])
            for line in adapter(envelope)
        ]
    return CheckReport(result.fsm_name, tuple(found), tuple(result.info))
