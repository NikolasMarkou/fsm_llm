"""FSM-LLM Synthesis
=================

Runtime synthesis of conversation procedures: a strong model compiles a goal into a
finite state machine, gates check it, a library stores it, and a cheap model runs it as a
pushed child of a host conversation.

The parts: the policy (limits, the G5 gate, abort injection), the gates (G1 to G6a, and G6b
as ``run_g6b``), the compile and repair loop with ``obtain`` and its approval gate, the
library and the ``SynthesizeExecutor``.

The executor is what runs a ``synthesize`` state inside the engine
(``API(executors=...)``); an ``API`` without it refuses a definition that holds one.

Import it by name, ``from fsm_llm.synthesis import SynthesisError``;
``import fsm_llm`` never loads it.

Install:
    pip install "llm-fsm[synthesis]"  (the extra adds no third-party dependency)
"""

from __future__ import annotations

# Version info: imported via __version__.py to stay in sync
from .__version__ import __version__  # noqa: F401
from .dryrun import analyze_dryrun
from .exceptions import (
    LibraryError,
    SynthesisError,
    SynthesisRefusedError,
)
from .executor import SynthesizeExecutor
from .gates import GateFinding, GateReport, run_gates, verify_stored
from .library import FSMLibrary, LibraryMatch, LibraryRecord, digest_of
from .policy import (
    PolicyFinding,
    SynthesisPolicy,
    check_policy,
    inject_abort,
    needs_approval,
    strip_abort,
)
from .results import synthesis_run_result
from .simulation import SimulationReport, run_g6b
from .synthesizer import (
    CompileResult,
    FSMSynthesizer,
    Procedure,
    ProcedureApprovalRequest,
    reviewer_from_hitl,
)

__all__ = [
    "CompileResult",
    "FSMLibrary",
    "FSMSynthesizer",
    "GateFinding",
    "GateReport",
    "LibraryError",
    "LibraryMatch",
    "LibraryRecord",
    "PolicyFinding",
    "Procedure",
    "ProcedureApprovalRequest",
    "SimulationReport",
    "SynthesisError",
    "SynthesisPolicy",
    "SynthesisRefusedError",
    "SynthesizeExecutor",
    "analyze_dryrun",
    "check_policy",
    "digest_of",
    "inject_abort",
    "needs_approval",
    "reviewer_from_hitl",
    "run_g6b",
    "run_gates",
    "strip_abort",
    "synthesis_run_result",
    "verify_stored",
]
