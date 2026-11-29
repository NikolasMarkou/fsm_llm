"""``python -m fsm_llm.synthesis``: compile a goal into a gate-checked FSM and print the report.

    python -m fsm_llm.synthesis --goal TEXT --return-key K [--return-key K2] [--input K] [--model M]
        [--env-file F] [--library DIR] [--save-fsm NAME --fsm-library DIR [--overwrite]]

``FSMSynthesizer.obtain`` compiles (or reuses a stored procedure of ``--library DIR``, the digest
named synthesis store); stdout is one JSON object: ``status``, ``digest``, ``lifecycle``, ``label``,
``source``, ``rounds`` (failure codes per repair round), ``seconds``, ``usage``, ``gates_passed``,
``definition`` (the plain FSM after ``strip_abort``), ``check`` (``check_fsm`` errors and warnings),
``saved`` and ``refused``. The CLI never approves (no reviewer: a compile that needs approval fails
closed) and the label says what the gates did and did not prove.

``--save-fsm NAME --fsm-library DIR`` also writes the plain FSM to the core library (``fsm-llm
--library DIR --name NAME`` chats with it), only when the abort path strips off exactly, every state
is a conversation state and ``check_fsm`` finds no error (warnings are saved and printed); a refusal
is exit 1 with the report still printed. Exit codes: 0 ok; 1 a compile that never passed, a refusal,
a missing model or an unreadable library (one stderr line, round codes and fixed text, never
provider text); 2 a usage error; 130 Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fsm_llm.cli_support import (
    add_env_file,
    apply_env_file,
    exit_main,
    report_error,
    run_cli,
)
from fsm_llm.constants import CLI_EXIT_FAILURE, CLI_EXIT_OK
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.core.fsm_library import LibraryError as FSMLibraryError
from fsm_llm.core.fsm_library import fsm_path, save_fsm
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.llm import LiteLLMInterface, resolve_model

from .constants import LIFECYCLE_VERIFIED
from .exceptions import SynthesisError
from .gates import GATES
from .library import FSMLibrary
from .policy import strip_abort
from .synthesizer import FSMSynthesizer, Procedure

_PROG = "python -m fsm_llm.synthesis"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG, description="Compile a goal into a gate-checked FSM"
    )
    add = parser.add_argument
    add("--goal", required=True, help="what the procedure must do (text)")
    add("--return-key", action="append", required=True, dest="return_keys", metavar="K")
    add("--input", action="append", default=[], dest="inputs", metavar="K")
    add("--model", "-m", help="the compiling model (default: env LLM_MODEL)")
    add("--library", type=Path, metavar="DIR", help="the synthesis library")
    add("--save-fsm", metavar="NAME", help="also save the plain FSM (--fsm-library)")
    add("--fsm-library", type=Path, metavar="DIR", help="the core FSM library")
    add("--overwrite", action="store_true", help="--save-fsm replaces a name")
    add_env_file(parser)
    parser.set_defaults(func=_run, parser=parser)
    return parser


def _refusal(procedure: Procedure, plain: Any, errors: list[str]) -> str | None:
    """Why this is not a plain FSM the core library may hold, else ``None``."""
    if plain is None:
        return "the abort path does not strip off exactly"
    kinds = {kind_of(s).name for s in procedure.definition.states.values()}
    if kinds - {"conversation"}:
        return f"not a plain FSM: it has {', '.join(sorted(kinds - {'conversation'}))} states"
    return f"check_fsm error: {errors[0]}" if errors else None


def _run(args: argparse.Namespace) -> int:
    if bool(args.save_fsm) != bool(args.fsm_library):
        args.parser.error("--save-fsm and --fsm-library go together")
    apply_env_file(args)
    path = fsm_path(args.fsm_library, args.save_fsm) if args.save_fsm else None
    if path and path.exists() and not args.overwrite:
        raise FSMLibraryError(f"{args.save_fsm!r} exists (--overwrite)", code="exists")
    synthesizer = FSMSynthesizer(
        LiteLLMInterface(model=resolve_model(args.model)),
        library=FSMLibrary(args.library) if args.library else None,
    )
    try:
        procedure = synthesizer.obtain(
            args.goal, inputs=args.inputs, return_keys=args.return_keys
        )
    except SynthesisError as exc:  # fixed text and round codes, never provider text
        rounds = exc.details.get("rounds", [])
        codes = "; ".join(",".join(r) for r in rounds)
        report_error(_PROG, f"error: {exc} (codes by round: {codes})")
        print(json.dumps({"status": "failed", "error": str(exc), "rounds": rounds}))
        return CLI_EXIT_FAILURE
    plain = strip_abort(procedure.data)
    check = check_fsm(plain, inputs=args.inputs)
    record = procedure.record
    lifecycle = record.lifecycle if record else LIFECYCLE_VERIFIED
    approver = record.provenance["approved_by"] if record else None
    who = f"approved by {approver}" if approver else "not approved"
    report: dict[str, Any] = {
        "status": "ok",
        "digest": procedure.digest,
        "lifecycle": lifecycle,
        "label": f"{lifecycle}, {who}, not proven correct",
        "source": procedure.source,
        "rounds": procedure.rounds,
        "seconds": procedure.seconds,
        "usage": procedure.usage.model_dump(mode="json"),
        "gates_passed": record.provenance["gates_passed"] if record else GATES,
        "definition": plain,
        "check": {"errors": check.errors, "warnings": check.warnings},
        "saved": None,
        "refused": _refusal(procedure, plain, check.errors) if path else None,
    }
    # DECISION plan-2026-11-28T175224-276ef57a/D-056
    # A model-written procedure reaches the core FSM library only as the stripped plain FSM, after
    # `check_fsm` found no error. Do NOT save `procedure.data` (the abort state and `procedure_abort`
    # fail `check_fsm`), do NOT skip the check because the gates passed (G1 to G6a are not `check_fsm`)
    # and do NOT call the result correct.
    if path and not report["refused"]:
        saved = save_fsm(
            args.fsm_library,
            args.save_fsm,
            plain,
            overwrite=args.overwrite,
            inputs=args.inputs,
        )
        report["saved"] = {"path": str(saved.path), "warnings": saved.warnings}
    print(json.dumps(report))
    if report["refused"]:
        report_error(_PROG, f"not saved: {report['refused']}")
    return CLI_EXIT_FAILURE if report["refused"] else CLI_EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code (0, 1 or 130).

    Interface contract: a usage error or ``--help`` raises ``SystemExit`` (argparse, code 2); a
    missing model, an unreadable library, a refused goal or key name and a compile that never passed
    are one stderr line and exit 1, never a traceback.
    """
    return run_cli(
        _build_parser(),
        argv,
        prog=_PROG,
        errors=(ModelNotConfiguredError, FSMLibraryError, SynthesisError, ValueError),
    )


def main_cli() -> None:
    """Entry point of ``python -m fsm_llm.synthesis``: exit with ``main()``'s code."""
    exit_main(main)


if __name__ == "__main__":
    main_cli()
