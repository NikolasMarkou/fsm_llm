"""FSM-LLM Synthesis
=================

Runtime synthesis of conversation procedures: a strong model compiles a goal into a finite
state machine, gates check it, a library stores it, and the host conversation runs it as an
evaluated graph.

A host writes a state with a ``synthesize`` field. Core loads it as ``call`` states, and
``SynthesisRegistry`` serves what they name: the compile, which is a document
(``documents/compile.json``) run as a frame, and the run count of the library.
``SynthesisRegistry.obtain`` runs the same compile with no host conversation.

The parts under it: the policy (limits, the G5 gate), the gates (G1 to G6a, and G6b as
``run_g6b``), the prompts and the reply judge, the library, and the graph and library
primitives (``create_graph_tools``: six tools a ``call`` state applies in place).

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
from .gates import GateFinding, GateReport, run_gates, verify_stored
from .host import Obtained, SynthesisRegistry
from .library import FSMLibrary, LibraryMatch, LibraryRecord, digest_of
from .policy import (
    PolicyFinding,
    SynthesisPolicy,
    check_policy,
    needs_approval,
)
from .primitives import create_graph_tools
from .procedures import procedure_source
from .results import synthesis_run_result
from .simulation import SimulationReport, run_g6b

__all__ = [
    "FSMLibrary",
    "GateFinding",
    "GateReport",
    "LibraryError",
    "LibraryMatch",
    "LibraryRecord",
    "Obtained",
    "PolicyFinding",
    "SimulationReport",
    "SynthesisError",
    "SynthesisPolicy",
    "SynthesisRefusedError",
    "SynthesisRegistry",
    "analyze_dryrun",
    "check_policy",
    "create_graph_tools",
    "digest_of",
    "needs_approval",
    "procedure_source",
    "run_g6b",
    "run_gates",
    "synthesis_run_result",
    "verify_stored",
]
