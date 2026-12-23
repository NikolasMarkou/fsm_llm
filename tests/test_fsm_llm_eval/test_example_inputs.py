"""The stdin scripts of ``EXAMPLE_INPUTS`` against the examples' ``input()`` calls
(plan 0068b055 step 12.22, live finding D6).

The harness pipes one script per interactive example. A script that does not
match what the example asks for fails quietly: ``react_hitl_combined`` was sent
``"Search for weather in Paris\\ny\\n..."``; the task never called a gated tool, no
approval was asked, and the ``y`` ran as a second task. The scan is static
(AST over the example source, read only).

Shapes the scan understands:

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
EXAMPLE_SCRIPT_NAMES = scorer.EXAMPLE_SCRIPT_NAMES

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_QUIT = {"quit", "exit", "q"}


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


def _uses_run_interactive(tree: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "run_interactive"
        for n in ast.walk(tree)
    )


def _lines(name: str) -> list[str]:
    script = EXAMPLE_INPUTS[name]
    assert script.endswith("\n"), "a script ends with a newline"
    return script.splitlines()


def _tree(name: str) -> ast.AST:
    return ast.parse(_script_path(name).read_text(encoding="utf-8"))


def _all_interactive_scripts() -> list[str]:
    found = []
    for script in EXAMPLE_SCRIPT_NAMES:
        for path in sorted(_EXAMPLES.glob(f"*/*/{script}")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            if _input_calls(tree) or _uses_run_interactive(tree):
                directory = f"{path.parts[-3]}/{path.parts[-2]}"
                found.append(
                    directory + ("_manual" if script == "run_manual.py" else "")
                )
    return found


_NAMES = sorted(EXAMPLE_INPUTS)
_BUILDER = [n for n in _NAMES if _uses_run_interactive(_tree(n))]
_LOOPS = [n for n in _NAMES if n not in _BUILDER]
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
