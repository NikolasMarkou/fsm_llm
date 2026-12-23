"""The converters behind ``fsm-llm-validate --upgrade``, the one place a user's file is rewritten.

``upgrade_fsm_file`` brings an older FSM file to the current definition version;
``upgrade_executable_file`` converts a 1.x executable document (``convert_envelope``)
or a ``workflow`` body. Each result must load before anything is written, the write
is atomic and a refusal leaves the file byte-identical. This is the only reader of
a 1.x executable document: do not add a second.

``import fsm_llm`` loads this module, so what only the executable converter needs is
imported inside the function.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.legacy import rename_removed_state_fields
from fsm_llm.core.definitions.limits import nests_deeper_than
from fsm_llm.core.definitions.schema import (
    SCHEMA_VERSION_DEFAULT,
    SCHEMA_VERSION_OLDEST,
    parse_version,
)
from fsm_llm.fileio import atomic_write
from fsm_llm.logging import logger

from .result import FSMValidationResult

# Deepest container nesting a file may have and still be REWRITTEN. The dump is
# `indent=2`, whose cost grows with the square of the depth. The loader bounds the
# nesting of JsonLogic OPERATORS, not of data values (a list inside an `in` argument,
# `llm.tools` or an unknown key is not walked), so a definition it accepts can be
# deeper than this cap. Such a file is refused here, before `json.dumps`.
_MAX_NESTING_DEPTH = 256

# The body keys each 1.x ``kind`` could write.
# Refuse what 2.0 would read differently, never pass it through or drop it: a 1.x document would load as a different one.
_BODY_KEYS = {
    "fsm": {"fsm"},
    "strategy": {"fsm", "strategy"},
    "procedure": {"fsm", "provenance"},
    "pattern": {"fsm", "extends", "options_schema", "options", "variants", "run"},
    "workflow": {"initial_step_id", "steps"},
}


@dataclass(frozen=True)
class UpgradeResult:
    """What an upgrade did.

    ``rewritten``: the file now holds the current format. ``refusal``: why an asked
    upgrade was NOT done, or None when it was done or there was nothing to do; a
    refusal is the failure the command exits 1 on. ``report`` (an executable file
    only): the report of the converted document, else of the refusal lines.
    """

    rewritten: bool
    refusal: str | None = None
    report: FSMValidationResult | None = None


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """`json` object hook: a repeated key would be dropped by a rewrite."""
    seen: set[str] = set()
    repeated: set[str] = set()
    for key, _ in pairs:
        (repeated if key in seen else seen).add(key)
    if repeated:
        raise ValueError(f"duplicate key(s) {sorted(repeated)}")
    return dict(pairs)


def _read_for_rewrite(path: str, encoding: str = "utf-8") -> tuple[str, dict[str, Any]]:
    """``(real path, object)`` of a file a command may rewrite.

    A symlink is followed. Raises for a file that cannot be read, is not JSON, holds no
    object or repeats a key (a rewrite would drop one).
    """
    target = os.path.realpath(path)
    with open(target, encoding=encoding) as f:
        data = json.load(f, object_pairs_hook=_no_duplicate_keys)
    if not isinstance(data, dict):
        raise ValueError("the file must hold a JSON object")
    return target, data


def _replace_file(target: str, data: dict[str, Any]) -> None:
    """Replace *target* with *data* as indented JSON, the file mode kept.

    Atomic: ``fileio.atomic_write``. Raises ``OSError`` or ``ValueError``
    (a lone surrogate in a string) and then *target* is as it was.
    """
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    mode = stat.S_IMODE(os.stat(target).st_mode)
    atomic_write(target, text, chmod=mode, newline="\n")


def upgrade_fsm_file(path: str) -> UpgradeResult:
    """Upgrade an older FSM file to the current definition version, in place.

    Renames each state's ``completion`` to ``llm``, stamps the version and loads
    the result as an ``FSMDefinition`` before the write. A symlink is followed:
    the link is kept and its target rewritten. An omitted, current or newer
    ``version`` is nothing to do.

    Never raises. ``refusal`` names why the file was NOT upgraded (an I/O failure,
    invalid or duplicate-key JSON, a template, a file that does not load, a
    ``version`` that is no N.M text from ``SCHEMA_VERSION_OLDEST`` up, nesting
    deeper than ``_MAX_NESTING_DEPTH``); the file is then left byte-identical.

    Rewriting normalises the file (indent 2, LF line endings, numbers
    re-serialised) and changes its ``fsm_id`` and library digest.
    """
    # Load through `FSMDefinition` first and rewrite only a declared N.M in [4.0, default): never downgrade, and write atomically.
    # Never narrow the two `except Exception` below: a very deep file raises RecursionError and the contract is "never raises".
    try:
        target, data = _read_for_rewrite(path)
    except Exception as e:  # OSError, ValueError, RecursionError, ...
        return _refuse(path, str(e) or type(e).__name__)
    if (
        "template" in data
    ):  # a rewrite would keep the unexpanded text of a template wrong
        return _refuse(
            path, "it is a template (a `template` header): it is never rewritten"
        )
    try:
        FSMDefinition(**data)
    except Exception as e:  # pydantic ValidationError, TypeError, RecursionError
        detail = " ".join(str(e).split())[:200] or type(e).__name__
        return _refuse(path, f"it does not load as an FSM definition ({detail})")

    if "version" not in data:
        return UpgradeResult(rewritten=False)  # already the default: nothing to do
    version = data["version"]
    if not isinstance(version, str):
        return _refuse(path, "its 'version' is not a string")
    parsed = parse_version(version)
    oldest = parse_version(SCHEMA_VERSION_OLDEST)
    current = parse_version(SCHEMA_VERSION_DEFAULT)
    if parsed is None or oldest is None or current is None or parsed < oldest:
        return _refuse(
            path,
            f"version {version!r} is not an N.M version from {SCHEMA_VERSION_OLDEST} "
            "up, so it may be the file's own revision",
        )
    if parsed >= current:
        return UpgradeResult(rewritten=False)  # nothing to do, not a failure
    if nests_deeper_than(data, _MAX_NESTING_DEPTH):
        return _refuse(path, f"it is nested more than {_MAX_NESTING_DEPTH} levels deep")
    try:
        data = rename_removed_state_fields(data)
        data["version"] = SCHEMA_VERSION_DEFAULT
        FSMDefinition(**data)
    except Exception as e:  # ValueError (both spellings), pydantic ValidationError, ...
        detail = " ".join(str(e).split())[:200] or type(e).__name__
        return _refuse(path, f"the upgraded definition does not load ({detail})")

    try:
        _replace_file(target, data)
    except (OSError, ValueError) as e:  # ValueError: a lone surrogate in a string
        return _refuse(path, str(e))
    logger.info(f"Upgraded '{path}' to definition version {SCHEMA_VERSION_DEFAULT}")
    return UpgradeResult(rewritten=True)


def upgrade_executable_file(path: str) -> UpgradeResult:
    """Convert a 1.x executable file, or one with the removed ``workflow`` body, to the
    current envelope, in place.

    A symlink is followed (the link is kept, its target rewritten), the file mode
    is kept and a byte order mark is not written back. A current document is
    nothing to do.

    Never raises. ``refusal`` names why the file was NOT converted: it cannot be
    read, the converter refuses it, the converted document does not load
    (operator origin; the base of a preset is not looked up) or the write fails.
    Every refusal leaves the file byte-identical.
    """
    from fsm_llm.core.definitions.executable import (
        ExecutableDocumentError,
        has_workflow_body,
        is_envelope_1x,
    )

    from .executable import load_executable  # the loader stays out of an FSM upgrade

    report = None
    try:
        # a byte order mark is accepted (the registry reads one) and not written back
        target, data = _read_for_rewrite(path, "utf-8-sig")
    except Exception as e:  # the report says why, never "run --upgrade" again
        reason = str(e) or type(e).__name__
        lines = (f"document: cannot be read for a rewrite: {reason}",)
        name = {"id": os.path.basename(path)}
        return _refuse(path, reason, _refused_report(name, lines))
    try:
        if not (is_envelope_1x(data) or has_workflow_body(data)):
            logger.info(f"Nothing to do for '{path}': the document is current")
            return UpgradeResult(rewritten=False)
        try:
            converted = convert_envelope(data) if is_envelope_1x(data) else dict(data)
            if has_workflow_body(converted):
                converted = _convert_workflow(converted)
        except ExecutableDocumentError as e:
            report = _refused_report(data, e.problems)
            return _refuse(path, str(e), report)
        report = load_executable(converted, base_unavailable=True)[1]
        if not report.is_valid:
            return _refuse(
                path,
                f"the converted document does not load ({report.errors[0]})",
                report,
            )
        _replace_file(target, converted)
        if note := _label_note(data):
            report.add_warning(note)
    except Exception as e:  # the file is the user's: any failure leaves it alone
        reason = str(e) or type(e).__name__
        # a report always, or the command would print the old "convert it with --upgrade" line
        refused = report or _refused_report(data, (f"document: {reason}",))
        return _refuse(path, reason, refused)
    logger.info(f"Upgraded '{path}' to executable envelope 2.0")
    return UpgradeResult(rewritten=True, report=report)


#: Targets a converted ``call`` cannot run: each applies primitives that no converted graph
#: binds, and the command has no registry.
_NEEDS_PRIVATE_TOOLS = ("reasoning.solve", "reasoning.simple_calculator")


def _is_text_map(value: object) -> bool:
    return isinstance(value, Mapping) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    )


def _step_problem(step: Mapping[str, Any]) -> str | None:
    """Why the executable step *step* cannot be a ``call`` state, or ``None``."""
    target = step.get("target")
    parts = step.get("input_parts") or {}
    if not isinstance(target, str) or not target:
        return "it names no target"
    if not (
        _is_text_map(step.get("inputs") or {})
        and _is_text_map(step.get("returns") or {})
    ):
        return "its inputs and returns are not maps of text to text"
    if not isinstance(parts, Mapping) or not all(
        isinstance(part, list)
        and all(
            isinstance(p, Mapping)
            and _is_text_map({"label": p.get("label"), "key": p.get("key")})
            for p in part
        )
        for part in parts.values()
    ):
        return "its input_parts are not lists of {label, key} texts"
    if target in _NEEDS_PRIVATE_TOOLS:
        return (
            f"target {_shown(target)} needs tools no converted graph binds: rebuild it"
        )
    return None


def _convert_workflow(document: Mapping[str, Any]) -> dict[str, Any]:
    """A ``workflow`` document as a graph body: a chain of ``call`` states.

    Converts only a chain of steps that each run one executable, with the same
    inputs and returns. A step id that is no identifier is renamed to one, and so
    is the key that holds its answer, in the readers and in ``contract.outputs``.
    Raises ``ExecutableDocumentError`` with one line per step it cannot convert.
    """
    from fsm_llm.core.definitions.call_chain import DONE, FAILED, ChainStep, call_chain
    from fsm_llm.core.definitions.executable import ExecutableDocumentError

    body = document["body"]
    steps = body.get("steps")
    found: list[tuple[str, Mapping[str, Any]]] = []
    problems: list[str] = []
    names: dict[str, str] = {}
    current = body.get("initial_step_id")
    seen: set[str] = set()
    while isinstance(steps, Mapping) and current in steps and current not in seen:
        seen.add(current)
        step = steps[current]
        kind = step.get("type") if isinstance(step, Mapping) else None
        if (
            kind == "AutoStep"
            and not step.get("action")
            and not step.get("next_step_id")
        ):
            current = None  # the closing step the builder added
            break
        if kind != "ExecutableStep" or step.get("error_step_id"):
            problems.append(
                f"step {_shown(current)}: only a chain of executable steps converts"
            )
            break
        name = "".join(c if c.isascii() and c.isalnum() else "_" for c in current)
        if not name.isidentifier() or name in (DONE, FAILED, *names.values()):
            problems.append(f"step {_shown(current)}: rename it to a unique identifier")
            break
        names[current] = name
        if problem := _step_problem(step):
            problems.append(f"step {_shown(current)}: {problem}")
        found.append((current, step))
        current = step.get("success_step_id")
    if not problems and (current is not None or len(seen) != len(steps or ())):
        problems.append(
            "body: only one chain from the first step to the closing step converts"
        )
    if problems or not found:
        lines = tuple(problems or ["body: there is no executable step to convert"])
        raise ExecutableDocumentError(f"not converted: {lines[0]}", problems=lines)
    answers = {
        f"executable_{raw}_answer": f"executable_{name}_answer"
        for raw, name in names.items()
    }

    def read(key: str) -> str:
        return answers.get(key, key)

    chain = []
    for raw, step in found:
        inputs: dict[str, Any] = {
            p: read(k) for p, k in (step.get("inputs") or {}).items()
        }
        for parameter, parts in (step.get("input_parts") or {}).items():
            inputs[parameter] = [(part["label"], read(part["key"])) for part in parts]
        returns = {
            answers[f"executable_{raw}_answer"]: "answer",
            **(step.get("returns") or {}),
        }
        chain.append(ChainStep(names[raw], step["target"], inputs, returns))
    identity = {
        key: document[key] for key in ("name", "description") if document.get(key)
    }
    contract = dict(document.get("contract") or {})
    if isinstance(contract.get("outputs"), list):
        contract["outputs"] = [read(key) for key in contract["outputs"]]
    graph = {**identity, "version": SCHEMA_VERSION_DEFAULT, **call_chain(chain)}
    return {**document, "contract": contract, "body": {"fsm": graph}}


def _refused_report(
    data: Mapping[str, Any], problems: tuple[str, ...]
) -> FSMValidationResult:
    """The report of a document the converter refuses: its lines as ``[schema]`` errors."""
    from fsm_llm.text import capped_line

    result = FSMValidationResult(
        capped_line(data.get("id"), 80) or "Unnamed executable"
    )
    for line in problems:
        result.add_error(f"[schema] {line}")
    return result


def _refuse(
    path: str, reason: str, report: FSMValidationResult | None = None
) -> UpgradeResult:
    logger.warning(f"Not upgrading '{path}': {reason}")
    return UpgradeResult(rewritten=False, refusal=reason, report=report)


# `import fsm_llm` loads this module, so what only the converter needs is imported inside it.
def _shown(value: object) -> str:
    from fsm_llm.text import capped_line

    return repr(capped_line(str(value), 60))


def convert_envelope(document: object) -> dict[str, Any]:
    """A 1.x executable document as envelope 2.0: a new dict, *document* is not changed.

    ``kind`` is dropped and ``schema_version`` set to ``"2.0"``. A ``procedure``
    moves ``body.provenance`` to ``metadata.provenance`` (written even when empty:
    it is the mark of a procedure). A ``pattern`` renames ``body.run`` to
    ``body.agent`` and loses ``run.agent_type``. ``body.fsm`` is never rewritten.
    The result is not checked: load it before writing it.

    Raises ``ExecutableDocumentError`` (``problems``: one line per refusal) for a
    document that is not 1.x and for anything 2.0 cannot say with the same meaning.
    """
    from fsm_llm.core.definitions.executable import (
        MAX_DOCUMENT_DEPTH,
        PROBLEM_LINE_CHARS,
        ExecutableDocumentError,
    )
    from fsm_llm.core.definitions.executable_instance import substitute_variables
    from fsm_llm.text import capped_line

    def refused(problems: list[str]) -> ExecutableDocumentError:
        lines = tuple(capped_line(line, PROBLEM_LINE_CHARS) for line in problems)
        message = f"not converted to envelope 2.0: {lines[0]}"
        return ExecutableDocumentError(message, problems=lines)

    if not isinstance(document, Mapping):
        raise refused(["document: must be a JSON object"])
    if nests_deeper_than(document, MAX_DOCUMENT_DEPTH):
        raise refused([f"document: nests deeper than {MAX_DOCUMENT_DEPTH} levels"])
    if problem := _not_convertible(document):
        raise refused([problem])
    # a copy with no recursion that takes a read-only mapping too (`deepcopy` does neither)
    converted: dict[str, Any] = substitute_variables(document, {})
    if problems := _move_1x_fields(converted):
        raise refused(problems)
    # the version is written where a reader looks for it, next to the format id
    header = {key: converted.pop(key) for key in ("schema", "schema_version")}
    return {**header, **converted}


def _not_convertible(document: Mapping[str, Any]) -> str | None:
    """Why the header is no 1.x header of a known ``kind``, or None."""
    from fsm_llm.core.definitions.executable import is_envelope_1x

    if document.get("schema") != "fsm-llm/executable":
        return 'schema: not an executable document ("fsm-llm/executable")'
    version = document.get("schema_version")
    parsed = parse_version(version)
    if "schema_version" in document and (parsed is None or parsed[0] not in (1, 2)):
        return f"schema_version: {_shown(version)} is not a version this release reads"
    if not is_envelope_1x(document):
        return "document: it is already format 2.0 (no `kind`): nothing to convert"
    if parsed is not None and parsed[0] == 2:
        return "kind: a 2.0 document has no `kind`"
    kind = document.get("kind")
    if not isinstance(kind, str) or kind not in _BODY_KEYS:
        return f"kind: unknown kind {_shown(kind)}"
    return None


def _move_1x_fields(document: dict[str, Any]) -> list[str]:
    """Rewrite *document* (a private copy, a known ``kind``) in place; the refusals."""
    kind = document.pop("kind")
    document["schema_version"] = "2.0"
    body = document.get("body")
    requires = document.get("requires", {})
    metadata = document.get("metadata", {})
    if not (
        isinstance(body, dict)
        and isinstance(requires, dict)
        and isinstance(metadata, dict)
    ):
        return ["body, requires, metadata: each must be a JSON object"]
    problems = [
        f"body: a {kind} body has no key {_shown(key)}"
        for key in body
        if key not in _BODY_KEYS[kind]
    ]
    problems += [
        f"requires.handlers names {_shown(name)}: a handler binding no longer exists; "
        "register the name as a primitive and call it from a `call` state"
        for name in _entries(requires.pop("handlers", []))
    ]
    if kind == "strategy" and not isinstance(body.get("strategy"), dict):
        problems.append("body.strategy: a strategy document declares it")
    if kind in ("fsm", "procedure") and "provenance" in metadata:
        problems.append(
            "metadata.provenance: 2.0 reads it as the mark of a procedure; rename the key"
        )
    if kind == "procedure":
        provenance = body.pop("provenance", {})
        # 1.x checked its values; 2.0 keeps them in the free `metadata`
        if not isinstance(provenance, dict) or not all(
            value is None
            or isinstance(value, str)
            or (isinstance(value, list) and all(isinstance(v, str) for v in value))
            for value in provenance.values()
        ):
            problems.append(
                "body.provenance: must be an object of texts, lists of texts and nulls"
            )
        document["metadata"] = {**metadata, "provenance": provenance}
    if kind == "pattern":
        problems += _move_run_block(body)
    return problems


def _entries(value: object) -> list[Any]:
    """The entries of a list field 2.0 no longer has (a non-list is one entry)."""
    return value if isinstance(value, list) else [value]


def _label_note(document: Mapping[str, Any]) -> str | None:
    """The note for a ``run.agent_type`` that differed from the id (converted, so dropped)."""
    body = document.get("body")
    run = body.get("run") if isinstance(body, Mapping) else None
    label = run.get("agent_type") if isinstance(run, Mapping) else None
    if label is None or label == document.get("id"):
        return None
    return (
        f"dropped body.run.agent_type {_shown(label)}: it only named the agent in logs "
        "and errors, and a run is now named by its id"
    )


def _move_run_block(body: dict[str, Any]) -> list[str]:
    """``body.run`` as ``body.agent``, in place; the refusals of a pattern body."""
    from .executable_pattern import _dollar_problems

    written = "run" in body
    run = body.pop("run", {})
    if not isinstance(run, dict):
        return ["body.run: must be a JSON object"]
    preset = body.get("extends") is not None
    problems = []
    if preset and set(run) - {"hooks"}:
        problems.append("body.run: a preset adds only options")
    problems += [
        "body.run.hooks binds "
        f"{_shown(hook.get('hook') if isinstance(hook, dict) else hook)}: a run hook no "
        "longer exists; say it in the graph (a state, a `set`, a `call` of a primitive)"
        for hook in _entries(run.pop("hooks", []))
    ]
    for name in ("run_output_keys", "seconds_exempt"):
        problems += [
            f"body.run.{name} names {_shown(entry)}: the field no longer exists"
            for entry in _entries(run.pop(name, []))
        ]
    run.pop("agent_type", None)  # a label of logs and errors (see `_label_note`)
    problems += [
        f"body: {line}"
        for line in _dollar_problems(body.get("fsm"), body.get("variants"))
    ]
    # A pattern is read off its shape: keep `agent` unless options or variants mark it.
    schema = body.get("options_schema")
    declares = isinstance(schema, dict) and schema.get("properties")
    if not preset and (written or not (declares or body.get("variants"))):
        body["agent"] = run
    return problems
