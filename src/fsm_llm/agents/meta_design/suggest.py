"""
Suggestions: what to fix next in a draft, derived by code from the checker's findings.

No model call. ``suggestions_from(check)`` turns the findings of a ``DraftCheck`` into numbered
``Suggestion`` records; ``change_for(suggestions, which)`` turns a choice of them into ONE change
text for the refine path (``/fix 2``, ``/fix all``, D-007 of plan 030aea07). The words come from
one table, ``TEMPLATES``, with an entry for EVERY check code; the finding's own message is echoed
(defanged and capped) and never trusted as an instruction.

Interface contract
------------------
``suggestions_from(check, *, cap=SUGGESTION_CAP) -> tuple[Suggestion, ...]``
  (an agent's ``contract`` findings and its shared call result ``body`` warning are the base
  pattern's own and are left out, D-022)
  numbered 1..n in a stable order: errors, then warnings, then notes (a finding the checker never
  asks a model to repair is severity ``info``), each group in the order of the report; findings
  of one ``(code, where)`` are one suggestion (a document-level finding, ``where == ""``, is kept
  apart by its message, so two refused executables stay two); at most ``cap`` are returned.
  ``ValueError`` for a ``cap`` below 1.
``change_for(suggestions, which) -> str``
  ``which`` is ``"all"`` (every error and warning; the notes only once no error or warning is
  left, so one ``/fix all`` after another reaches them) or an iterable of
  suggestion numbers. One line of at most ``CHANGE_CHARS`` characters, with no control character,
  no ``[ ] < >`` and no backtick, so it cannot spell a fence or a marker line of the refine prompt.
  When the items do not all fit, the first ones are kept and a closing clause counts the rest.
  ``ValueError`` (a plain message) for no suggestions, an unknown number, an empty choice, a
  non-number.
``Suggestion`` (frozen)
  ``number``, ``severity`` (``error``, ``warning`` or ``info``), ``code``, ``where``, ``title``
  (templated, a plain sentence), ``detail`` (the finding's message, defanged), ``change`` (the
  sentence sent to refine).
``TEMPLATES``
  ``code -> (title, change)``, ``str.format`` strings over ``at`` (``state 'x'`` or ``the draft``),
  ``detail`` and ``hint``. A code that has no entry gets ``GENERIC``; a test fails when a code the
  checker can emit has none.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from fsm_llm.agents.constants import MetaDefaults

from .checks import DraftCheck, DraftFinding, plain

__all__ = [
    "CHANGE_CHARS",
    "GENERIC",
    "SUGGESTION_CAP",
    "TEMPLATES",
    "Suggestion",
    "change_for",
    "suggestions_from",
]

SUGGESTION_CAP = 12
# Room below the cap of one refine change (``REFINE_CHANGE_CHARS``), so the build prompt never cuts
# the text: derived, so the two cannot drift apart.
CHANGE_CHARS = MetaDefaults.REFINE_CHANGE_CHARS - 500
_ITEM_CHARS = 300
_TITLE_CHARS = 120
_QUOTE_CHARS = 140  # the finding quoted inside a change
_HEAD_ONE = "Fix this problem in the draft and change nothing else: "
_HEAD_MANY = "Fix these problems in the draft and change nothing else: "
_RANK = {"error": 0, "warning": 1, "info": 2}
_TAIL_RESERVE = 50  # the closing "(N more problems are not listed here.)" clause

# code -> (title, change). ``{at}`` is "state 'x'" or "the draft", ``{detail}`` the finding's own
# message, ``{hint}`` its repair hint (empty when it has none). The change is an instruction in
# code's words that quotes the finding as data after a colon.
TEMPLATES: dict[str, tuple[str, str]] = {
    # the loader and the validator (check_fsm)
    "not-an-object": (
        "The draft is not a JSON object",
        "Answer with the whole draft ({at}) as one JSON object. {detail}",
    ),
    "schema": (
        "A part of the draft does not match the format in {at}",
        "Make {at} match the format the document needs: {detail}",
    ),
    "structure": (
        "The structure is wrong in {at}",
        "Fix the structure of {at} so the draft loads: {detail}",
    ),
    "validator-warning": (
        "A warning about {at}",
        "Look at {at} and fix this warning: {detail}",
    ),
    "ungated-key": (
        "A required key in {at} gates nothing",
        "In {at}, either add a transition condition that waits for the required keys or drop "
        "the keys that nothing waits on: {detail}",
    ),
    # data-flow (flow.py)
    "undeclared-read": (
        "A condition in {at} reads a key nothing collects",
        "In {at}, a condition reads a key that no earlier state collects: add that key to the "
        "required keys or a field extraction of an earlier state, or change the condition: {detail}",
    ),
    "undeclared-input": (
        "An input of {at} is never collected",
        "In {at}, an input is not collected on every path to it: collect it in an earlier state, "
        "or stop using it: {detail}",
    ),
    "unresolvable-read": (
        "A condition in {at} reads a key by a computed name",
        "In {at}, make each condition read a key by its plain name: {detail}",
    ),
    "bulk-extraction": (
        "{at} extracts data with no declared fields",
        "In {at}, list the keys to collect as required keys or field extractions instead of "
        "free extraction instructions only: {detail}",
    ),
    "return-key-undeclared": (
        "A result key is never produced in {at}",
        "At {at}, make sure a state collects the key the run must return: {detail}",
    ),
    "return-key-not-guaranteed": (
        "A result key may be missing at the end in {at}",
        "At {at}, gate the route to the end on the key the run must return, so it is always set: {detail}",
    ),
    # liveness (flow.py)
    "shadowed-edge": (
        "An edge in {at} can never fire",
        "In {at}, an unconditional edge with a lower priority number hides another edge: give the "
        "hidden edge a condition and a lower number, or delete one of the two: {detail}",
    ),
    "permanent-tie": (
        "Equal unconditional edges in {at}",
        "In {at}, give the unconditional edges different priorities so one of them wins without "
        "asking the classifier: {detail}",
    ),
    "trap": (
        "A loop in {at} has no way to an end",
        "At {at}, add an edge out of the loop that leads toward a terminal state: {detail}",
    ),
    "cycle-no-exit": (
        "A loop in {at} cannot be left",
        "At {at}, make an edge out of the loop able to fire, for example by relaxing its "
        "condition, or add an unconditional exit: {detail}",
    ),
    "path-exceeds-budget": (
        "The shortest route from {at} is long",
        "Shorten the route from {at} by merging steps that ask for related data, or leave it as "
        "it is: {detail}",
    ),
    # the model-free rules of check_fsm
    "hollow-state": (
        "{at} asks for data and then moves on without it",
        "In {at}, make the edges out of the state wait for the keys it asks for (a condition on "
        "those keys), or remove the required keys it does not need: {detail}",
    ),
    "silent-state": (
        "{at} says nothing",
        "In {at}, write response instructions that say what the bot says there, or make it a "
        "router (no extraction, a value test on every edge): {detail}",
    ),
    "negation-operands": (
        "A negation in {at} has too many operands",
        "In {at}, give each negation one operand, or combine the tests with and or or. {hint} "
        "{detail}",
    ),
    "pass-through-gate": (
        "{at} waits for data that is already there",
        "Remove the wait in {at}. {hint} {detail}",
    ),
    "narration-state": (
        "{at} moves on at once",
        # no `{detail}`: it repeats the two ids the hint names, and with a long id it would push
        # the end of the hint (the fix) past the cap of one change (plan fbd481b2 step 8.1)
        "In {at}, let the user talk first. {hint}.",
    ),
    "redundant-gate": (
        "A condition in {at} decides nothing",
        # the hint (the checker's own fix) comes first: it names the edge to remove, so the
        # target is still in the change when a long state id makes the text hit the cap
        # No `{detail}`: it names the same two states again and a cut mid-word would end the
        # sentence; the finding itself is still the `detail` of the suggestion.
        "In {at}: {hint}.",
    ),
    # a role the draft declares and no state names (core/verify/roles.py)
    "unused-role": (
        "A role of {at} is used by no state",
        "In {at}: {hint}.",
    ),
    # a role the host catalog cannot back (core/verify/roles.py, given a catalog)
    "role-connection-unknown": (
        "A role of {at} names a connection the host does not have",
        "In {at}: {hint}.",
    ),
    "role-tool-unknown": (
        "A role of {at} lists a tool the host does not have",
        "In {at}: {hint}.",
    ),
    "role-approval-unknown": (
        "A role of {at} names an approval the host does not have",
        "In {at}: {hint}.",
    ),
    "role-flagged-tool-no-approval": (
        "A role of {at} holds a tool that needs approval and has no approval",
        "In {at}: {hint}.",
    ),
    "role-approval-without-tools": (
        "A role of {at} names an approval and lists no tools",
        "In {at}: {hint}.",
    ),
    "role-side-effect-unapproved": (
        "A role of {at} holds a tool that no approval gates",
        "In {at}: {hint}.",
    ),
    "role-taint": (
        "{at} takes a key from an open-world tool and holds a tool that acts",
        "In {at}: {hint}.",
    ),
    # the load steps of a workflow or agent document (check_executable)
    "body": (
        "The body of the draft has a problem in {at}",
        "In {at}, fix the body of the draft: {detail}",
    ),
    "variables": (
        "A variable of the draft is wrong in {at}",
        "In {at}, fix the variables of the draft: {detail}",
    ),
    "inputs": (
        "An input of the draft is misused in {at}",
        "In {at}, fix how the draft uses its inputs: {detail}",
    ),
    "contract": (
        "The draft does not keep its contract in {at}",
        "In {at}, make the steps read only keys that an earlier step or the input provides: {detail}",
    ),
    "names": (
        "The draft names something that does not exist in {at}",
        "In {at}, name only tools and executables that exist and are allowed: {detail}",
    ),
    "model": (
        "The draft uses something a model may not write in {at}",
        "In {at}, remove what a model may not write, and use only the allowed executables: {detail}",
    ),
}
# What a code gets when the table has no entry (a future code): the finding's words, as data.
GENERIC = (
    "A problem in {at}",
    "Fix this problem found by the checker in {at}: {detail}",
)


@dataclass(frozen=True)
class Suggestion:
    """One numbered thing to fix; see the module contract. Every text is defanged."""

    number: int
    severity: str
    code: str
    where: str
    title: str
    detail: str
    change: str

    def as_dict(self) -> dict[str, object]:
        return {
            "number": self.number,
            "severity": self.severity,
            "code": self.code,
            "where": self.where,
            "title": self.title,
            "detail": self.detail,
            "change": self.change,
        }


def _at(where: str) -> str:
    return f"state '{where}'" if where else "the draft"


def _severity(finding: DraftFinding) -> str:
    return finding.severity if finding.repairable else "info"


def _suggestion(
    number: int, severity: str, code: str, where: str, detail: str, hint: str
) -> Suggestion:
    title, change = TEMPLATES.get(code, GENERIC)
    values = {"at": _at(where), "detail": detail, "hint": hint}
    # the change quotes the finding shorter than the detail shows it (the sentence is the fix)
    quoted = {**values, "detail": plain(detail, _QUOTE_CHARS)}
    heading = plain(title.format(**values), _TITLE_CHARS)
    return Suggestion(
        number=number,
        severity=severity,
        code=code,
        where=where,
        title=heading[:1].upper() + heading[1:],
        detail=detail,
        change=plain(" ".join(change.format(**quoted).split()), _ITEM_CHARS),
    )


def suggestions_from(
    check: DraftCheck, *, cap: int = SUGGESTION_CAP
) -> tuple[Suggestion, ...]:
    """The numbered suggestions of ``check``; see the module contract."""
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError(f"cap must be an int of at least 1, got {cap!r}")
    groups: dict[tuple[str, str, str], list[DraftFinding]] = {}
    for finding in check.findings:
        # DECISION plan-2026-11-30T235344-030aea07/D-022
        # An agent's `contract` findings are the data-flow and liveness warnings of the BASE
        # pattern it extends (plan_execute's own `check_result` and `execute_step` states, always
        # the same for every agent built on it): no edit of the task text or an option can change
        # them, so offering them as a fix sent a model call after a defect it cannot touch (first
        # live agent build, step 13). They carry no `where` (the state is inside the message), so the
        # rule reads the code. /check and save still show them. A workflow's `contract` findings are
        # errors about keys the user's steps read and stay suggestions. Do NOT show them as info
        # notes and do NOT hide them from /check (the verdict stays the checker's own).
        # Plan 86494fb1 D-006: the same holds for the `body` warning of the base's two call states
        # that share `call_result` (a preset adds no state). Every other `body` finding stays.
        if check.kind == "agent" and (
            finding.code == "contract"
            or (finding.code == "body" and "also writes" in finding.message)
        ):
            continue
        # a finding of the document (no state) is told apart by its words
        key = (finding.code, finding.where, "" if finding.where else finding.message)
        groups.setdefault(key, []).append(finding)
    ordered = sorted(
        groups.values(), key=lambda g: _RANK[_severity(g[0])]
    )  # stable: report order inside a rank
    found: list[Suggestion] = []
    for number, group in enumerate(ordered[:cap], start=1):
        first = group[0]
        detail = plain("; ".join(dict.fromkeys(f.message for f in group)), _ITEM_CHARS)
        hint = next((f.fix for f in group if f.fix), "")
        found.append(
            _suggestion(number, _severity(first), first.code, first.where, detail, hint)
        )
    return tuple(found)


def _numbers(which: str | Iterable[int], by_number: dict[int, Suggestion]) -> list[int]:
    if isinstance(which, str):
        if which != "all":
            raise ValueError(
                f"say 'all' or a list of suggestion numbers, not {plain(which, 30)!r}"
            )
        wanted = [n for n, s in by_number.items() if s.severity != "info"]
        # With no error or warning left, "all" is every note: refusing it made the user name each number.
        return wanted or list(by_number)
    chosen: list[int] = []
    for n in which:
        if isinstance(n, bool) or not isinstance(n, int):
            raise ValueError(
                f"a suggestion number is a whole number, not {plain(str(n), 30)!r}"
            )
        if n not in by_number:
            raise ValueError(
                f"there is no suggestion {n} (the numbers are 1 to {len(by_number)})"
            )
        chosen.append(n)
    if not chosen:
        raise ValueError("choose at least one suggestion number, or 'all'")
    return sorted(set(chosen))


def change_for(suggestions: Iterable[Suggestion], which: str | Iterable[int]) -> str:
    """ONE change text for the suggestions chosen by ``which``; see the module contract."""
    items = {s.number: s for s in suggestions}
    if not items:
        raise ValueError("there is nothing to fix: the draft has no suggestions")
    chosen = [items[n] for n in _numbers(which, items)]
    head = _HEAD_ONE if len(chosen) == 1 else _HEAD_MANY
    parts: list[str] = []
    used = len(head)
    for i, s in enumerate(chosen):
        part = s.change if len(chosen) == 1 else f"({s.number}) {s.change}"
        # room for the closing clause unless this is the last item
        room = _TAIL_RESERVE if i < len(chosen) - 1 else 0
        if parts and used + len(part) + 1 + room > CHANGE_CHARS:
            parts.append(f"({len(chosen) - i} more problems are not listed here.)")
            break
        parts.append(part)
        used += len(part) + 1
    return plain(head + " ".join(parts), CHANGE_CHARS)
