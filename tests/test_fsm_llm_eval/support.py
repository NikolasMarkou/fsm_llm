"""``scripts/eval_examples.py`` as the module ``scorer`` (``scripts/`` is not a package)."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import eval_examples as scorer

__all__ = ["scorer"]
