"""The template expander: a pure function from a template document to a core definition dict.

Layer ``core`` (One Graph plan 984b4c50, step 5, D-004 and D-007). A TEMPLATE is an FSM document
with a top-level ``template`` header and two pieces of syntax; ``expand_document`` evaluates it at
load, BEFORE ``FSMDefinition`` validation, so every later stage (check, run) sees a plain
definition. A document with no ``template`` key is returned as the same object, untouched: its
``fsm_id`` and every byte of its requests stay what they were.

Syntax (every other ``$``-prefixed key inside a template is a ``reserved_key`` error; a value that
must be spelled with a ``$`` key is built by an expression, ``{"$": {"obj": ["$ref", "x"]}}``):

- ``{"template": {"id": "<id>", "options": {...defaults...}}}``: the header, dropped from the
  output. ``options`` are the declared options and their defaults; a caller may override a
  declared one and no other (``unknown_option``).
- ``{"$": <JsonLogic>}`` (the only key): replaced by the value of the expression, evaluated over
  ``{"options": {...}}`` plus the names bound by the enclosing ``$each`` nodes. The operators are
  the ones of a gate (``check_logic_operators``): pure, bounded, no clock, no effect, no model, no
  context. ``options.NAME`` must name an option (``unbound_option``); the check reads the first
  segment only.
- ``{"$each": {"over": <expr>, "as": "item", "index": "i", "do": <node>}}`` (``index`` optional):
  ``over`` yields a list; ``do`` is expanded once per element with the element and its position
  bound to the names ``as`` and ``index``. In a LIST, an element whose only key is ``$each`` is
  spliced: its results become elements of the enclosing list. In an OBJECT, the key ``$each``
  holds one spec or a list of specs whose ``do`` is ``{"$key": <expr>, "$value": <node>}``; the
  pairs become entries of the enclosing object, beside its static keys (``duplicate_key`` on a
  collision).

Every state of the output gets ``origin`` = the template id (the expander is the only writer; a
template state that sets ``origin`` is ``origin_set``). The ``fsm_id`` of the result is the
digest of the EXPANDED definition as always; ``template_identity`` is the digest of the template
document plus the effective options.

Interface contract:

- ``is_template(doc)``: a plain key check (``"template" in doc``), the one detector.
- ``expand_document(doc, options=None) -> dict``: ``doc`` itself when it is no template, else the
  expanded dict. Raises ``ExpansionError`` (an ``FSMError`` and a ``ValueError``, ``code`` one of
  ``EXPANSION_CODES``, never a raw ``RecursionError``).
- ``expand_template(doc, options=None, *, template_id) -> dict``: the pure body: ``options`` is
  the effective mapping (no merging, no header reading), ``doc`` may carry the header, which is
  dropped. Never mutates its arguments; the result shares no object with them.
- ``template_identity(doc, options=None) -> str``: 64 hex, sha256 of the canonical JSON of the
  document and the effective options (the recipe of ``definition_digest``).
- ``template_syntax_found(doc) -> bool``: True for a top-level ``template`` key or any dict key
  of the expander's own syntax at any depth (``$``, ``$each``, ``$key``, ``$value``); the model
  refusals (G5 and V7, code ``template-set``) read it. ``$hole`` of a pattern body is another
  mechanism and is not syntax of this module.
- ``expand_with_options(doc, options) -> dict``: the entry of a ``pattern`` body (plan b6b24aef
  step 1): the header is ``{"id": ...}`` alone, the effective options are exactly the *options*
  the pattern resolved (one option mechanism, so a header ``options`` is ``bad_header``), and an
  option value that could carry syntax into the document is refused first
  (``refuse_option_syntax``).
- ``refuse_option_syntax(options)``: ``ExpansionError`` code ``option_syntax`` for a dict key
  starting with ``$`` at any depth of an option value, ``option_marker`` for a text holding
  ``{{``; ``details["option"]`` names the option, never its value.
- ``option_reads(expression) -> list[str]``: the option names (first segment after ``options.``)
  an expression reads, in order, each once; ``ValueError`` for a malformed tree.

The walk is iterative (a trampoline of generators over an explicit stack), so a deep document
raises ``too_deep`` and never ``RecursionError``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Generator, Iterator, Mapping
from typing import Any

from fsm_llm.constants import (
    MAX_EXPAND_DEPTH,
    MAX_EXPAND_EVALUATIONS,
    MAX_EXPAND_ITEMS,
    MAX_EXPAND_NODES,
    MAX_EXPAND_OUTPUT_BYTES,
)
from fsm_llm.core.expressions import evaluate_logic

from .errors import FSMError
from .limits import STATE_ORIGIN_MAX_LENGTH
from .transition import _logic_read_names, check_logic_operators

__all__ = [
    "EXPANSION_CODES",
    "TEMPLATE_KEY",
    "TEMPLATE_SYNTAX_KEYS",
    "ExpansionError",
    "expand_document",
    "expand_template",
    "expand_with_options",
    "is_template",
    "option_reads",
    "refuse_option_syntax",
    "template_identity",
    "template_syntax_found",
]

#: The top-level key that marks a document as a template (and holds its header).
TEMPLATE_KEY = "template"
#: The dict keys that are syntax of this module, wherever they sit.
TEMPLATE_SYNTAX_KEYS: frozenset[str] = frozenset({"$", "$each", "$key", "$value"})

#: The closed vocabulary of ``ExpansionError.code``.
EXPANSION_CODES: frozenset[str] = frozenset(
    {
        "bad_header",
        "bad_template_id",
        "unknown_option",
        "unbound_option",
        "bad_expression",
        "bad_each",
        "bad_each_source",
        "bad_binding",
        "option_syntax",
        "option_marker",
        "reserved_key",
        "duplicate_key",
        "origin_set",
        "non_json",
        "not_object",
        "too_many_nodes",
        "too_deep",
        "too_many_items",
        "too_many_evaluations",
        "output_too_large",
    }
)

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,99}$")
_BINDING = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SHOWN = 60
_EACH_KEYS = frozenset({"over", "as", "index", "do"})
_PAIR_KEYS = frozenset({"$key", "$value"})
_HEADER_KEYS = frozenset({"id", "options"})


class ExpansionError(FSMError, ValueError):
    """A template could not be expanded.

    ``ExpansionError(message, *, code, details=None)``: ``code`` is one of ``EXPANSION_CODES``.
    A ``ValueError`` too, so a caller that maps ``ValueError`` to a refusal shows the message.
    """

    def __init__(
        self, message: str, *, code: str, details: dict[str, Any] | None = None
    ):
        super().__init__(message, details)
        self.code = code


def _shown(text: Any) -> str:
    """A document string as the messages show it: capped, quoted."""
    return repr(str(text)[:_SHOWN])


def is_template(doc: Any) -> bool:
    """Whether *doc* is a template: a mapping with the ``template`` key (a plain key check)."""
    return isinstance(doc, Mapping) and TEMPLATE_KEY in doc


def template_syntax_found(doc: Any) -> bool:
    """Whether *doc* carries a top-level ``template`` key or any key of the expander's syntax.

    Iterative, never raises, a container met twice is walked once (a cycle ends).
    """
    if isinstance(doc, Mapping) and TEMPLATE_KEY in doc:
        return True
    seen: set[int] = set()
    stack: list[Any] = [doc]
    while stack:
        node = stack.pop()
        if not isinstance(node, (Mapping, list, tuple)) or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Mapping):
            if any(key in TEMPLATE_SYNTAX_KEYS for key in node):
                return True
            stack.extend(node.values())
        else:
            stack.extend(node)
    return False


class _Budget:
    """The counters of one expansion."""

    def __init__(self) -> None:
        self.nodes = 0
        self.evaluations = 0

    def charge(self) -> None:
        self.nodes += 1
        if self.nodes > MAX_EXPAND_NODES:
            raise ExpansionError(
                f"the template expands past {MAX_EXPAND_NODES} nodes",
                code="too_many_nodes",
            )

    def evaluation(self) -> None:
        self.evaluations += 1
        if self.evaluations > MAX_EXPAND_EVALUATIONS:
            raise ExpansionError(
                f"the template runs more than {MAX_EXPAND_EVALUATIONS} expressions",
                code="too_many_evaluations",
            )


def _scalar(value: Any, what: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ExpansionError(
        f"{what} holds a value that is not JSON ({type(value).__name__})",
        code="non_json",
    )


def _copy_json(value: Any, budget: _Budget, what: str) -> Any:
    """A deep, JSON-checked copy of *value*: iterative, bounded in depth and nodes."""
    if not isinstance(value, (Mapping, list, tuple)):
        budget.charge()
        return _scalar(value, what)
    root: Any = {} if isinstance(value, Mapping) else []
    stack: list[tuple[Any, Any, int]] = [(value, root, 1)]
    budget.charge()
    while stack:
        source, target, depth = stack.pop()
        if depth > MAX_EXPAND_DEPTH:
            raise ExpansionError(
                f"{what} is nested deeper than {MAX_EXPAND_DEPTH}", code="too_deep"
            )
        pairs: Iterator[tuple[Any, Any]] = (
            iter(source.items()) if isinstance(source, Mapping) else enumerate(source)
        )
        for key, child in pairs:
            budget.charge()
            if isinstance(source, Mapping) and not isinstance(key, str):
                raise ExpansionError(
                    f"{what} has a key that is not a string", code="non_json"
                )
            if isinstance(child, (Mapping, list, tuple)):
                made: Any = {} if isinstance(child, Mapping) else []
                stack.append((child, made, depth + 1))
            else:
                made = _scalar(child, what)
            if isinstance(target, dict):
                target[key] = made
            else:
                target.append(made)
    return root


def option_reads(expression: Any) -> list[str]:
    """The option names *expression* reads: the first segment after ``options.``, each once, in order.

    The one reader of "which options does this expression name": the evaluator (``unbound_option``)
    and the verifier of a pattern template (V4) both call it. ``ValueError`` for a tree the walk
    refuses (the evaluator reports it as ``bad_expression``).
    """
    found: dict[str, None] = {}
    for name in _logic_read_names(expression):
        if isinstance(name, str) and name.startswith("options."):
            found[name.split(".")[1]] = None
    return list(found)


class _Run:
    """One expansion: the options, the budget and the expression evaluator."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        self.budget = _Budget()
        self.options = _copy_json(options, self.budget, "the options")
        if not isinstance(self.options, dict):
            raise ExpansionError("the options are not an object", code="bad_header")

    def evaluate(self, expression: Any, bindings: Mapping[str, Any], where: str) -> Any:
        """The value of *expression* over the options and *bindings*, as a fresh JSON copy."""
        self.budget.evaluation()
        try:
            check_logic_operators(expression)
            for option in option_reads(expression):
                if option not in self.options:
                    raise ExpansionError(
                        f"{where} reads the option {_shown(option)}, which is not declared",
                        code="unbound_option",
                    )
            value = evaluate_logic(expression, {"options": self.options, **bindings})
        except ExpansionError:
            raise
        except Exception as error:  # ValueError of the walk, a failed operator, a bound
            raise ExpansionError(
                f"{where} is not a valid expression: {str(error)[:_SHOWN]}",
                code="bad_expression",
            ) from error
        return _copy_json(value, self.budget, where)

    def each_runs(
        self, spec: Any, bindings: Mapping[str, Any], where: str
    ) -> tuple[Any, list[dict[str, Any]]]:
        """``(do, scopes)`` of one ``$each`` spec: the body and one binding map per element."""
        if not isinstance(spec, Mapping) or not {"over", "as", "do"} <= set(spec):
            raise ExpansionError(
                f"{where}: a $each spec has over, as and do", code="bad_each"
            )
        if not set(spec) <= _EACH_KEYS:
            raise ExpansionError(
                f"{where}: a $each spec has only over, as, index and do",
                code="bad_each",
            )
        names = [spec["as"]] + ([spec["index"]] if "index" in spec else [])
        for name in names:
            if (
                not isinstance(name, str)
                or not _BINDING.match(name)
                or name == "options"
                or name in bindings
            ):
                raise ExpansionError(
                    f"{where}: {_shown(name)} is not a free binding name",
                    code="bad_binding",
                )
        if len(set(names)) != len(names):
            raise ExpansionError(
                f"{where}: as and index name the same binding", code="bad_binding"
            )
        items = self.evaluate(spec["over"], bindings, f"{where} over")
        if not isinstance(items, list):
            raise ExpansionError(
                f"{where}: over does not yield a list", code="bad_each_source"
            )
        if len(items) > MAX_EXPAND_ITEMS:
            raise ExpansionError(
                f"{where}: over yields {len(items)} items, at most {MAX_EXPAND_ITEMS}",
                code="too_many_items",
            )
        scopes = []
        for position, item in enumerate(items):
            scope = {**bindings, names[0]: item}
            if len(names) == 2:
                scope[names[1]] = position
            scopes.append(scope)
        return spec["do"], scopes


_Request = tuple[Any, Mapping[str, Any]]
_Node = Generator[_Request, Any, Any]


def _node(node: Any, bindings: Mapping[str, Any], run: _Run) -> _Node:
    """Expand one node. Each ``yield (child, bindings)`` asks the trampoline for a child."""
    run.budget.charge()
    if isinstance(node, (list, tuple)):
        out: list[Any] = []
        for element in node:
            if isinstance(element, Mapping) and set(element) == {"$each"}:
                do, scopes = run.each_runs(element["$each"], bindings, "a list $each")
                for scope in scopes:
                    out.append((yield (do, scope)))
            else:
                out.append((yield (element, bindings)))
        return out
    if not isinstance(node, Mapping):
        return _scalar(node, "the template")
    if "$" in node:
        if len(node) != 1:
            raise ExpansionError("a $ node has no other key", code="reserved_key")
        return run.evaluate(node["$"], bindings, "a $ node")
    result: dict[str, Any] = {}
    for key, value in node.items():
        if not isinstance(key, str):
            raise ExpansionError("a key is not a string", code="non_json")
        if key == "$each":
            specs = value if isinstance(value, list) else [value]
            for spec in specs:
                do, scopes = run.each_runs(spec, bindings, "an object $each")
                if not isinstance(do, Mapping) or set(do) != _PAIR_KEYS:
                    raise ExpansionError(
                        "an object $each does {$key, $value}", code="bad_each"
                    )
                for scope in scopes:
                    entry = run.evaluate(do["$key"], scope, "a $key")
                    if not isinstance(entry, str) or not entry:
                        raise ExpansionError(
                            "a $key is not a non-empty string", code="bad_each"
                        )
                    if entry in result or entry in node:
                        raise ExpansionError(
                            f"the key {_shown(entry)} is produced twice",
                            code="duplicate_key",
                        )
                    result[entry] = yield (do["$value"], scope)
        elif key.startswith("$"):
            raise ExpansionError(
                f"the key {_shown(key)} is reserved in a template", code="reserved_key"
            )
        else:
            if key in result:
                raise ExpansionError(
                    f"the key {_shown(key)} is produced twice", code="duplicate_key"
                )
            result[key] = yield (value, bindings)
    return result


def _drive(root: Any, run: _Run) -> Any:
    """Run the generators of ``_node`` on an explicit stack: no Python recursion."""
    stack = [_node(root, {}, run)]
    send: Any = None
    while True:
        try:
            request = stack[-1].send(send)
        except StopIteration as done:
            stack.pop()
            if not stack:
                return done.value
            send = done.value
            continue
        if len(stack) >= MAX_EXPAND_DEPTH:
            raise ExpansionError(
                f"the template is nested deeper than {MAX_EXPAND_DEPTH}",
                code="too_deep",
            )
        stack.append(_node(request[0], request[1], run))
        send = None


def _check_id(template_id: Any) -> str:
    if not isinstance(template_id, str) or not _ID.match(template_id):
        raise ExpansionError(
            f"the template id {_shown(template_id)} is not a valid id",
            code="bad_template_id",
        )
    if (
        len(template_id) > STATE_ORIGIN_MAX_LENGTH
    ):  # pragma: no cover - _ID caps it lower
        raise ExpansionError("the template id is too long", code="bad_template_id")
    return template_id


def expand_template(
    doc: Mapping[str, Any],
    options: Mapping[str, Any] | None = None,
    *,
    template_id: str,
) -> dict[str, Any]:
    """Expand *doc* over *options* and stamp ``origin`` on every state (see the module doc)."""
    stamp = _check_id(template_id)
    if not isinstance(doc, Mapping):
        raise ExpansionError("a template is a JSON object", code="not_object")
    body = {key: value for key, value in doc.items() if key != TEMPLATE_KEY}
    run = _Run(options or {})
    result = _drive(body, run)
    if not isinstance(result, dict):  # pragma: no cover - a mapping expands to a dict
        raise ExpansionError("the expansion is not an object", code="not_object")
    states = result.get("states")
    for state in states.values() if isinstance(states, dict) else ():
        if isinstance(state, dict):
            if "origin" in state:
                raise ExpansionError(
                    "a template state sets origin: only the expander writes it",
                    code="origin_set",
                )
            state["origin"] = stamp
    size = len(
        json.dumps(result, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    if size > MAX_EXPAND_OUTPUT_BYTES:
        raise ExpansionError(
            f"the expansion is {size} bytes, at most {MAX_EXPAND_OUTPUT_BYTES}",
            code="output_too_large",
        )
    return result


def refuse_option_syntax(options: Mapping[str, Any]) -> None:
    """Refuse an option value that could put template syntax or a text marker into a document.

    A pattern fills holes (and text variables) BEFORE it expands, so an option value reaches the
    expander as document text: a dict key starting with ``$`` (``$``, ``$each``, ``$key``,
    ``$value``, and any other, which the expander refuses as ``reserved_key`` anyway) would be
    EVALUATED. Refused with ``option_syntax``; a text holding ``{{`` is refused with
    ``option_marker`` (a marker an option supplies must never reach a later text pass). The cost,
    named: a ``json`` option holding a JSON Schema ``$ref`` or ``$schema`` is refused in a
    template. Iterative, one pass; the message names the option only.
    """
    for name, value in options.items():
        stack: list[Any] = [value]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if isinstance(node, str):
                if "{{" in node:
                    raise ExpansionError(
                        f"the option {_shown(name)} holds a {{{{ marker: an option value "
                        "never carries one into a template",
                        code="option_marker",
                        details={"option": str(name)},
                    )
            elif isinstance(node, (Mapping, list, tuple)) and id(node) not in seen:
                seen.add(id(node))
                if isinstance(node, Mapping):
                    for key in node:
                        if isinstance(key, str) and key.startswith("$"):
                            raise ExpansionError(
                                f"the option {_shown(name)} holds a key starting with $: "
                                "an option value never carries template syntax",
                                code="option_syntax",
                                details={"option": str(name)},
                            )
                    stack.extend(node.values())
                else:
                    stack.extend(node)


def expand_with_options(
    doc: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]:
    """Expand the template *doc* of a pattern body over its resolved *options* (see the module doc).

    The header is exactly ``{"id": ...}`` (``bad_header`` otherwise: the options of a pattern are
    its options schema, there is no second declaration); *options* are the effective options
    as they are (validated by the pattern, never merged with a header), checked by
    ``refuse_option_syntax`` before anything is evaluated.
    """
    if not is_template(doc):
        raise ExpansionError("not a template: no template header", code="bad_header")
    header = doc[TEMPLATE_KEY]
    if not isinstance(header, Mapping) or set(header) != {"id"}:
        raise ExpansionError(
            "a pattern template header is {id}: its options are the options schema of the pattern",
            code="bad_header",
        )
    stamp = _check_id(header["id"])
    refuse_option_syntax(options)
    return expand_template(doc, options, template_id=stamp)


def _effective(
    doc: Mapping[str, Any], options: Mapping[str, Any] | None
) -> tuple[str, dict[str, Any]]:
    """``(template id, effective options)`` of a template: the header defaults, overridden."""
    header = doc[TEMPLATE_KEY]
    if not isinstance(header, Mapping) or not set(header) <= _HEADER_KEYS:
        raise ExpansionError(
            "the template header has only id and options", code="bad_header"
        )
    if "id" not in header:
        raise ExpansionError("the template header has no id", code="bad_header")
    declared = header.get("options", {})
    if not isinstance(declared, Mapping):
        raise ExpansionError("template options are an object", code="bad_header")
    given = options or {}
    unknown = sorted(str(name) for name in given if name not in declared)
    if unknown:
        raise ExpansionError(
            f"options not declared by the template: {_shown(', '.join(unknown))}",
            code="unknown_option",
        )
    return _check_id(header["id"]), {**declared, **given}


def expand_document(doc: Any, options: Mapping[str, Any] | None = None) -> Any:
    """*doc* itself when it is no template, else its expansion (header read, options merged)."""
    if not is_template(doc):
        return doc
    template_id, effective = _effective(doc, options)
    return expand_template(doc, effective, template_id=template_id)


def template_identity(doc: Any, options: Mapping[str, Any] | None = None) -> str:
    """The 64-hex digest of the template document plus its effective options.

    The recipe of ``definition_digest``: sha256 of ``json.dumps(payload, sort_keys=True)``.
    """
    if not is_template(doc):
        raise ExpansionError("not a template: no template header", code="bad_header")
    _template_id, effective = _effective(doc, options)
    budget = _Budget()
    payload = {
        "template": _copy_json(doc, budget, "the template"),
        "options": _copy_json(effective, budget, "the options"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
