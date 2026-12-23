"""No module of the package holds more than 800 lines of code.

A code line holds a token that is not a comment and is not part of a docstring. Blank lines,
comment lines and docstrings do not count: the limit is on code, so prose never forces a split.
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

from tests.test_fsm_llm_regression.support import source_modules

LIMIT = 800

_NOT_CODE = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
}
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def code_lines(text: str) -> int:
    docstring: set[int] = set()
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, _DOCUMENTED) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            docstring.update(
                range(first.lineno, (first.end_lineno or first.lineno) + 1)
            )
    code: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type not in _NOT_CODE:
            code.update(range(token.start[0], token.end[0] + 1))
    return len(code - docstring)


def module_sizes(repo: Path | None = None) -> dict[str, int]:
    modules = source_modules() if repo is None else source_modules(repo)
    return {
        name: code_lines(path.read_text(encoding="utf-8"))
        for name, path in modules.items()
    }


def size_problems(sizes: dict[str, int], limit: int = LIMIT) -> list[str]:
    return [
        f"{name} has {size} lines of code, over the limit of {limit}: split it"
        for name, size in sorted(sizes.items())
        if size > limit
    ]


def test_no_module_over_the_limit() -> None:
    problems = size_problems(module_sizes())
    assert problems == [], "\n" + "\n".join(problems)


def test_a_module_over_the_limit_fails(tmp_path: Path) -> None:
    src = tmp_path / "src" / "fsm_llm"
    src.mkdir(parents=True)
    (src / "__init__.py").write_text("", encoding="utf-8")
    (src / "big.py").write_text("x = 1\n" * 800, encoding="utf-8")
    assert size_problems(module_sizes(tmp_path)) == []
    with (src / "big.py").open("a", encoding="utf-8") as fh:
        fh.write("y = 2\n")
    assert size_problems(module_sizes(tmp_path)) == [
        "fsm_llm.big has 801 lines of code, over the limit of 800: split it"
    ]


def test_prose_does_not_count() -> None:
    text = (
        '"""A module docstring\n\nof three lines."""\n'
        "# a comment\n"
        "\n"
        "def f():\n"
        '    """A docstring."""\n'
        "    return (\n"
        "        1  # trailing comment on a code line\n"
        "    )\n"
    )
    assert code_lines(text) == 4
