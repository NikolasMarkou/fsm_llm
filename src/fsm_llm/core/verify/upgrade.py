"""``upgrade_fsm_file``: bring an older FSM file to the current definition version in place.

The upgrade is a structural transform then a stamp: the state field ``completion`` becomes
``llm`` (``core.definitions.legacy``), the version string is set, and the result must load as
an ``FSMDefinition`` before anything is written.

``fsm-llm-validate --upgrade`` is the one place a user's file is rewritten: it validates
first and rewrites only a file of a version from 4.0 up to below the current default (see
``upgrade_fsm_file``).

``convert_envelope`` is the second transform: a 1.x executable document to envelope 2.0, a
pure function of the dict. ``upgrade_executable_file`` is the same command for an executable
file: convert, load, then the same atomic replace as an FSM file.
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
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
from fsm_llm.logging import logger

from .result import FSMValidationResult

# Deepest container nesting a file may have and still be REWRITTEN. The dump is
# `indent=2`, whose cost grows with the square of the depth, and a parser whose
# recursion limit follows the stack (3.14 and later) accepts a 100,000-deep value.
# The loader bounds the nesting of JsonLogic OPERATORS (MAX_JSONLOGIC_DEPTH), not of
# data values: a condition at that depth with list arguments is about 108 containers
# deep, but a list nested inside an `in` argument, `llm.tools` or an unknown
# key is not walked, so a definition the loader accepts can be deeper than the cap
# (one 309 deep loads on CPython 3.11, where the recursion limit stops the loader
# near 500). Such a file is refused here, before `json.dumps`, not rewritten. 256 is
# more than 2x the operator maximum (108), and a dump at that depth is about 64 KB.
_MAX_NESTING_DEPTH = 256

# The body keys each 1.x ``kind`` could write.
# DECISION plan-2026-12-12T001207-8c77cf9e/D-120
# Refuse what 2.0 would read differently (a body key of another kind or of 2.0, a
# `metadata.provenance` it would take for a procedure, a strategy with no declaration). Do NOT
# pass it through or drop it: 2.0 has one body for every kind, so a refused or plain 1.x
# document would load as a different one. See D-120. The one field dropped, `run.agent_type`,
# only named the agent in logs and errors, and the upgrade warns of it (D-192).
_BODY_KEYS = {
    "fsm": {"fsm"},
    "strategy": {"fsm", "strategy"},
    "procedure": {"fsm", "provenance"},
    "pattern": {"fsm", "extends", "options_schema", "options", "variants", "run"},
    "workflow": {"initial_step_id", "steps"},
}


@dataclass(frozen=True)
class UpgradeResult:
    """What `upgrade_fsm_file` did.

    rewritten: the file now declares ``SCHEMA_VERSION_DEFAULT``.
    refusal: why an asked upgrade was NOT done (a sentence for the log), or
        None when it was done or there was nothing to do (a current, newer or
        omitted version). ``refusal is not None`` is the failure `main` exits 1 on.
    report: of a 1.x executable only, the report of the converted document
        (of the converter's refusal lines when it has none); else None.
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

    Atomic: a same-directory temp file and ``os.replace``. Raises ``OSError`` or ``ValueError``
    (a lone surrogate in a string) and then *target* is as it was.
    """
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    mode = stat.S_IMODE(os.stat(target).st_mode)
    fd, tmp_name = tempfile.mkstemp(dir=os.path.dirname(target), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    finally:
        # No-op after a successful os.replace, which consumed tmp_name.
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def upgrade_fsm_file(path: str) -> UpgradeResult:
    """Upgrade an older FSM file to the current definition version, in place.

    Contract:
        path: an FSM definition JSON file (a symlink is followed; the link is
            kept and its target rewritten).
        Returns: an `UpgradeResult`. ``rewritten`` is True after a rewrite.
            ``refusal`` names the reason when the file was NOT upgraded for a
            cause other than "already current or newer": an I/O failure,
            invalid JSON, a non-object top level, duplicate keys, a file that
            does not load as an FSM definition, a present non-string or empty
            ``version``, one outside ``[4.0, SCHEMA_VERSION_DEFAULT)``, or a
            file about to be rewritten that nests containers deeper than
            ``_MAX_NESTING_DEPTH`` (256). An omitted ``version`` already means
            the default: nothing to do.
        Never raises, whatever the file holds (a deeply nested one included):
        the reason is logged and the file is left byte-identical.
        The upgrade renames each state's ``completion`` to ``llm`` on the raw dict (a state
        holding both is refused), stamps the version, and loads the result as an
        ``FSMDefinition`` before the write; a result that does not load is a refusal and the
        file is left byte-identical.
        Rewriting normalises the file: indent 2, LF line endings, numbers
        re-serialised, key order and non-ASCII text kept; the new version is
        the default, so the file's ``fsm_id`` and library digest change.
    """
    # DECISION plan-2026-11-12T023759-9013b0e3/D-012
    # DECISION plan-2026-11-12T023759-9013b0e3/D-016 (supersedes the rewrite
    # rule of D-012: validate first, [4.0, default) only) and
    # plan-2026-11-12T023759-9013b0e3/D-017 (an omitted `version` is nothing to
    # do; the read and the load refuse on ANY exception)
    # Do NOT stamp the version before the file is known to be an FSM: a
    # package.json-like object, or an FSM whose `version` is its own revision
    # ("1.3.0", "3.0"), must stay byte-identical. Load it through
    # `FSMDefinition` first and rewrite only a declared N.M with
    # 4.0 <= v < default (the range the registry knows; below 4.0 is
    # "unknown", D-002). Refuse duplicate keys (a rewrite would drop one).
    # Do NOT downgrade (a "5.0" file is never touched), do NOT rewrite or
    # reformat a file when nothing changes (no write, mtime kept), do NOT write
    # to stdout (it holds the JSON report only; the upgrade is a logger.info),
    # and do NOT open the target for writing directly: the write is a
    # same-directory temp file + os.replace (the `session.py` pattern) so a
    # failure leaves the original intact. The cost is that a rewritten file
    # is normalised (indent 2; JSON has no comments to lose). Do NOT narrow the
    # two `except Exception` below: a 100,000-deep `[` file raises RecursionError
    # (not a ValueError) and the contract is "never raises".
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


def upgrade_executable_file(path: str, *, targets: Any = None) -> UpgradeResult:
    """Convert a 1.x executable file, or one with the removed ``workflow`` body, to the
    current envelope, in place.

    Contract:
        path: an executable document file (a symlink is followed; the link is kept and its
            target rewritten; the file mode is kept; a byte order mark is read and not
            written back).
        targets: ``None`` (the command has no registry) or an object with ``resolve_target``
            (a ``TargetResolver``): a workflow step whose target it does not answer as a frame
            is refused, one line per step. With none, only the targets known to need tools no
            converted graph binds (``_NEEDS_PRIVATE_TOOLS``) are refused.
        Returns: an `UpgradeResult`. ``rewritten`` is True after the file holds the converted
            document. A document that is not 1.x is nothing to do (no write, no refusal).
            ``refusal`` names the reason when a 1.x file was NOT converted: the file cannot
            be read for a rewrite, ``convert_envelope`` refuses it, the converted document
            does not load (``load_executable``, operator origin; the base of a preset is not
            looked up) or the write fails. ``report`` is what the command prints: the
            report of the converted document (with a warning naming a dropped
            ``run.agent_type``), else one ``[schema]`` error per refusal line of the converter
            or of the read.
        Never raises; every refusal leaves the file byte-identical.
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
                converted = _convert_workflow(converted, targets)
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


#: Targets the old meta-builder offered that a ``call`` cannot run: each applies primitives
#: (``reasoning_select``, ``reasoning_calculate``) that no converted graph binds.
_NEEDS_PRIVATE_TOOLS = ("reasoning.solve", "reasoning.simple_calculator")


def _is_text_map(value: object) -> bool:
    return isinstance(value, Mapping) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    )


def _step_problem(step: Mapping[str, Any], targets: Any) -> str | None:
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
    if targets is not None and targets.resolve_target(target) is None:
        return f"target {_shown(target)} is not a frame a call can run: rebuild it"
    return None


def _convert_workflow(
    document: Mapping[str, Any], targets: Any = None
) -> dict[str, Any]:
    """The document of a ``workflow`` body whose steps each run one executable (what the
    meta-builder wrote) with a graph body: a chain of ``call`` states with the same inputs and
    returns. A step id that is no identifier is renamed to one, and so is the key that holds
    its answer (``executable_<id>_answer``), in the readers and in ``contract.outputs``.

    Raises ``ExecutableDocumentError`` with one line per step this cannot say: a step of any
    other type (it names host functions, which have to be registered as primitives by hand),
    one with a malformed field and one whose target a ``call`` cannot run (*targets*).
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
        if problem := _step_problem(step, targets):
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

    ``kind`` is dropped and ``schema_version`` set to ``"2.0"``. A ``procedure`` moves
    ``body.provenance`` to ``metadata.provenance`` (written even when empty: it is the mark of
    a procedure). A ``pattern`` renames ``body.run`` to ``body.agent`` (a template with no
    options and no variants gets ``{}``, so it stays a pattern; a preset gets none) and loses
    ``run.agent_type`` (a label of logs and errors; ``upgrade_executable_file`` notes one that
    differed from the id). An empty ``requires.handlers``, ``run.hooks``,
    ``run.run_output_keys`` and ``run.seconds_exempt`` states nothing and is dropped.
    ``body.fsm`` is never rewritten. The result is not checked: load it before writing it.

    Raises ``ExecutableDocumentError`` (``problems``: one line per refusal) and, for a JSON
    value, nothing else: for a document that is not 1.x (one already 2.0 included), and for
    anything 2.0 cannot say with the same meaning.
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
