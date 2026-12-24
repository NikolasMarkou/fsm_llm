"""The stdin scripts of ``EXAMPLE_INPUTS`` against the examples' ``input()`` calls
(live finding D6).

The harness pipes one script per interactive example. A script that does not
match what the example asks for fails quietly: ``react_hitl_combined`` was sent
``"Search for weather in Paris\\ny\\n..."``; the task never called a gated tool, no
approval was asked, and the ``y`` ran as a second task. The scan is static
(AST over the example source, read only).

- task loop: ``input("Task: ")`` in a ``while True`` that stops on ``quit``;
- chat loop: ``input("You: ")`` in a loop that stops on ``quit``/``exit`` or when the
  conversation ends;
- approval prompt: an ``input()`` inside a function whose name contains
  ``approval`` or an ``Approve`` prompt: it consumes one line, ``y`` or ``n``, only
  when the agent calls a gated tool;
- builder session: ``run_interactive()``, which reads until EOF (a ``quit`` line is
  sent to the builder as a message, so the script must not carry one).
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.test_fsm_llm_eval.support import scorer

EXAMPLE_INPUTS = scorer.EXAMPLE_INPUTS

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _script_path(name: str) -> Path:
    base = name.removesuffix("_manual")
    script = "run_manual.py" if name.endswith("_manual") else "run.py"
    return _EXAMPLES / base / script


def _input_calls(tree: ast.AST) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "input"
    ]


def _prompt(call: ast.Call) -> str:
    arg = call.args[0] if call.args else None
    return arg.value if isinstance(arg, ast.Constant) else ""


def _is_approval(call: ast.Call) -> bool:
    return "approv" in _prompt(call).lower()


def _tree(name: str) -> ast.AST:
    return ast.parse(_script_path(name).read_text(encoding="utf-8"))


_NAMES = sorted(EXAMPLE_INPUTS)
# Examples with an approval prompt -> a regex the first task line must match so the
# agent calls a gated tool.
_GATED = {
    "agents/hitl_approval": r"\bsend\b.*\bemail\b",
    "agents/react_hitl_combined": r"\bpublish\b|\barchive\b",
}


class TestApprovalPrompts:
    """An example with an approval prompt: the line after the gated task is the answer."""

    def test_approval_examples_are_all_known(self):
        found = sorted(
            n for n in _NAMES if any(_is_approval(c) for c in _input_calls(_tree(n)))
        )
        assert found == sorted(_GATED)
