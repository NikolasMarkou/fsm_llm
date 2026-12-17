"""Which context keys a RAW state names, and where: the one walker of the model-origin gates.

V7 (``executable_model``), the ``call.eval`` gate (``eval_gate``) and synthesis gate G5
(``synthesis/policy``) all read it. It says where a name stands and nothing more: whether the
name may stand there is each gate's own policy, with its own codes and messages.

Interface contract:

- ``key_uses(state, reads) -> Iterator[KeyUse]``: every position of a model-written RAW state (a
  dict, before any typed load) that names a context key, in a fixed order. ``reads(position,
  expression)`` gives the names of one JsonLogic expression (the positions of
  ``EXPRESSION_POSITIONS``), so how an expression is read is the caller's choice. A part of the
  wrong shape names nothing: the loader or the caller refuses the shape. Never raises unless
  *reads* does.
- ``form_written_keys(state) -> Iterator[str]``: the keys a state writes through its form or a
  classification.
- ``items_of`` and ``strings_of``: the shape-tolerant readers of a raw list.

Pure: it reads the dict it is given and nothing else. Imports no engine module and no
``synthesis``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from fsm_llm.constants import DEFAULT_COMPLETION_RESULT_KEY
from fsm_llm.core.definitions.limits import DEFAULT_CALL_RESULT_KEY


class Kind(str, Enum):
    """What a state does with the name at a position."""

    READ = "read"
    WRITE = "write"
    DECLARE = "declare"
    HANDOFF = "handoff"


class Position(str, Enum):
    """A place of a raw state that names a context key."""

    FIELD = "field_extractions.field_name"
    FIELD_CONTEXT = "field_extractions.context_keys"
    CLASSIFICATION = "classification_extractions.field_name"
    CLASSIFICATION_CONTEXT = "classification_extractions.context_keys"
    REQUIRED = "required_context_keys"
    SCOPE_READ = "context_scope.read_keys"
    SCOPE_WRITE = "context_scope.write_keys"
    LLM_RESULT = "llm.result_key"
    #: the 4.x spelling of ``llm.result_key``
    COMPLETION_RESULT = "completion.result_key"
    CLEAR = "clear"
    SET = "set"
    SET_READ = "set expression"
    INPUT_READ = "call.inputs expression"
    #: the string form of ``call.inputs``: the first segment of the path
    INPUT_OBJECT = "call.inputs path"
    INPUT_NAME = "call.inputs name"
    INPUT_PARAMETER = "call.inputs parameter"
    CHOOSE = "call.choose.key"
    EVAL_READ = "call.eval.graph"
    CALL_RESULT = "call.result_key"
    RETURN_KEY = "call.returns key"
    #: each non-empty segment of the child output a return reads
    RETURN_PATH = "call.returns output"
    SYNTHESIZE_INPUT = "synthesize.inputs"
    SYNTHESIZE_RETURN = "synthesize.return_keys"
    SYNTHESIZE_RESULT = "synthesize.result_key"
    CONDITION_KEY = "conditions.requires_context_keys"
    CONDITION_READ = "conditions.logic"


_KINDS = {
    Position.FIELD: Kind.DECLARE,
    Position.FIELD_CONTEXT: Kind.READ,
    Position.CLASSIFICATION: Kind.WRITE,
    Position.CLASSIFICATION_CONTEXT: Kind.READ,
    Position.REQUIRED: Kind.DECLARE,
    Position.SCOPE_READ: Kind.READ,
    Position.SCOPE_WRITE: Kind.DECLARE,
    Position.LLM_RESULT: Kind.WRITE,
    Position.COMPLETION_RESULT: Kind.WRITE,
    Position.CLEAR: Kind.WRITE,
    Position.SET: Kind.WRITE,
    Position.SET_READ: Kind.READ,
    Position.INPUT_READ: Kind.READ,
    Position.INPUT_OBJECT: Kind.READ,
    Position.INPUT_NAME: Kind.READ,
    Position.INPUT_PARAMETER: Kind.HANDOFF,
    Position.CHOOSE: Kind.READ,
    Position.EVAL_READ: Kind.READ,
    Position.CALL_RESULT: Kind.WRITE,
    Position.RETURN_KEY: Kind.WRITE,
    Position.RETURN_PATH: Kind.HANDOFF,
    Position.SYNTHESIZE_INPUT: Kind.READ,
    Position.SYNTHESIZE_RETURN: Kind.WRITE,
    Position.SYNTHESIZE_RESULT: Kind.WRITE,
    Position.CONDITION_KEY: Kind.READ,
    Position.CONDITION_READ: Kind.READ,
}

#: The positions whose names come out of a JsonLogic expression, through ``reads``.
EXPRESSION_POSITIONS = frozenset(
    {
        Position.SET_READ,
        Position.INPUT_READ,
        Position.EVAL_READ,
        Position.CONDITION_READ,
    }
)


@dataclass(frozen=True)
class KeyUse:
    """One name at one position. ``implicit`` marks the result key of a form that writes none:
    the name is then the form's default, which the document never spelled."""

    name: str
    position: Position
    implicit: bool = False

    @property
    def kind(self) -> Kind:
        return _KINDS[self.position]


ExpressionReader = Callable[[Position, object], Iterable[str]]


def items_of(value: object) -> list[Any]:
    """A list or tuple (a dumped definition holds tuples) as a list, else ``[]``."""
    return list(value) if isinstance(value, (list, tuple)) else []


def strings_of(value: object) -> Iterator[str]:
    """The string items of a list or tuple."""
    return (item for item in items_of(value) if isinstance(item, str))


def _named(position: Position, values: object) -> Iterator[KeyUse]:
    return (KeyUse(name, position) for name in strings_of(values))


def _mapping(value: object) -> Mapping[Any, Any]:
    return value if isinstance(value, dict) else {}


def _result_key(position: Position, config: object, default: str) -> Iterator[KeyUse]:
    if not isinstance(config, dict):
        return
    if "result_key" not in config:
        yield KeyUse(default, position, implicit=True)
    elif isinstance(config["result_key"], str):
        yield KeyUse(config["result_key"], position)


def _form_results(state: Mapping[str, Any]) -> Iterator[KeyUse]:
    yield from _result_key(
        Position.LLM_RESULT, state.get("llm"), DEFAULT_COMPLETION_RESULT_KEY
    )
    yield from _result_key(
        Position.COMPLETION_RESULT,
        state.get("completion"),
        DEFAULT_COMPLETION_RESULT_KEY,
    )


def _extractions(state: Mapping[str, Any]) -> Iterator[KeyUse]:
    for channel, name, context in (
        ("field_extractions", Position.FIELD, Position.FIELD_CONTEXT),
        (
            "classification_extractions",
            Position.CLASSIFICATION,
            Position.CLASSIFICATION_CONTEXT,
        ),
    ):
        for entry in items_of(state.get(channel)):
            if isinstance(entry, dict):
                yield from _named(name, [entry.get("field_name")])
                yield from _named(context, entry.get("context_keys"))


def _call_uses(call: Mapping[str, Any], reads: ExpressionReader) -> Iterator[KeyUse]:
    inputs = call.get("inputs")
    if isinstance(inputs, dict):
        for expression in inputs.values():
            for name in reads(Position.INPUT_READ, expression):
                yield KeyUse(name, Position.INPUT_READ)
        yield from _named(Position.INPUT_PARAMETER, list(inputs))
    elif isinstance(inputs, str):
        yield KeyUse(inputs.split(".", 1)[0], Position.INPUT_OBJECT)
    else:
        yield from _named(Position.INPUT_NAME, inputs)
    yield from _named(Position.CHOOSE, [_mapping(call.get("choose")).get("key")])
    nested = call.get("eval")
    if isinstance(nested, dict):
        for name in reads(Position.EVAL_READ, nested.get("graph")):
            yield KeyUse(name, Position.EVAL_READ)
    yield from _result_key(Position.CALL_RESULT, call, DEFAULT_CALL_RESULT_KEY)
    returns = _mapping(call.get("returns"))
    for key in returns:
        yield KeyUse(str(key), Position.RETURN_KEY)
    for output in returns.values():
        for part in str(output).split("."):
            if part:
                yield KeyUse(part, Position.RETURN_PATH)


def key_uses(state: Mapping[str, Any], reads: ExpressionReader) -> Iterator[KeyUse]:
    """Every context-key name *state* declares, reads, writes or hands on (see the module text).

    Order: extractions, ``required_context_keys``, ``context_scope``, the result keys of the llm
    forms, ``clear``, ``set`` (each key, then what its expression reads), the ``call``, the
    ``synthesize`` field, then each condition of each edge. G5's findings follow this order."""
    yield from _extractions(state)
    yield from _named(Position.REQUIRED, state.get("required_context_keys"))
    scope = _mapping(state.get("context_scope"))
    yield from _named(Position.SCOPE_READ, scope.get("read_keys"))
    yield from _named(Position.SCOPE_WRITE, scope.get("write_keys"))
    yield from _form_results(state)
    yield from _named(Position.CLEAR, state.get("clear"))
    for key, expression in _mapping(state.get("set")).items():
        yield KeyUse(str(key), Position.SET)
        for name in reads(Position.SET_READ, expression):
            yield KeyUse(name, Position.SET_READ)
    call = state.get("call")
    if isinstance(call, dict):
        yield from _call_uses(call, reads)
    nested = _mapping(state.get("synthesize"))
    yield from _named(Position.SYNTHESIZE_INPUT, nested.get("inputs"))
    yield from _named(Position.SYNTHESIZE_RETURN, nested.get("return_keys"))
    yield from _named(Position.SYNTHESIZE_RESULT, [nested.get("result_key")])
    for edge in items_of(state.get("transitions")):
        for condition in items_of(_mapping(edge).get("conditions")):
            if not isinstance(condition, dict):
                continue
            yield from _named(
                Position.CONDITION_KEY, condition.get("requires_context_keys")
            )
            for name in reads(Position.CONDITION_READ, condition.get("logic")):
                yield KeyUse(name, Position.CONDITION_READ)


def form_written_keys(state: Mapping[str, Any]) -> Iterator[str]:
    """The context keys a RAW state writes through its form or a classification: the effective
    ``result_key`` of a ``call`` or ``llm`` state and every classification ``field_name``.

    With ``set``, ``clear`` and ``call.returns`` these are the ways a state puts a value into a
    key. A result record replaces whatever the key held and a classification writes a listed key
    by design, so V7, G5 and the eval gate all refuse one that is handler-only."""
    results = [
        *_result_key(Position.CALL_RESULT, state.get("call"), DEFAULT_CALL_RESULT_KEY),
        *_form_results(state),
    ]
    yield from (use.name for use in results)
    for use in _extractions(state):
        if use.position is Position.CLASSIFICATION:
            yield use.name
