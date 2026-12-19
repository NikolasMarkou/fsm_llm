"""
Tests for the reasoning CLI JSON writers and printers.
"""

from __future__ import annotations

import io
import json
import sys
from typing import Any

from fsm_llm.reasoning import __main__ as cli
from fsm_llm.reasoning.__main__ import _format_json_output, _save_as_json
from fsm_llm.reasoning.solving import reasoning_summary


def _trace_info(types: list[str]) -> dict:
    trace = {
        "steps": ["analyze"],
        "reasoning_types_used": types,
        "final_confidence": 0.8,
    }
    return {"reasoning_trace": trace, "summary": "done"}


class TestSaveAsJson:
    def test_saved_trace_keeps_reasoning_types(self, tmp_path):
        path = tmp_path / "out.json"
        _save_as_json(path, "problem", "42", _trace_info(["a", "b"]))
        text = path.read_text(encoding="utf-8")
        assert "redacted" not in text
        data = json.loads(text)
        types = data["trace_info"]["reasoning_trace"]["reasoning_types_used"]
        assert types == ["a", "b"]


def _ascii_stream() -> io.TextIOWrapper:
    # newline="\n": the default translates "\n" to os.linesep on write ("\r\n" on Windows)
    return io.TextIOWrapper(
        io.BytesIO(), encoding="ascii", errors="strict", newline="\n"
    )


def _a2026_11_05_trace_info(**trace: Any) -> dict[str, Any]:
    trace = {
        "steps": ["a → b"],
        "final_confidence": 0.5,
        "total_steps": 1,
        "reasoning_types_used": ["analytical"],
        **trace,
    }
    return {
        "reasoning_trace": trace,
        "summary": reasoning_summary(trace),
    }


def _run_main(monkeypatch, argv, solution, trace_info):
    out, err = _ascii_stream(), _ascii_stream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(sys, "argv", ["reasoning", "a problem", *argv])
    monkeypatch.setattr(
        cli, "solve_problem_with_engine", lambda *a, **k: (solution, trace_info)
    )
    code = cli.main()
    out.flush()
    return code, out.buffer.getvalue().decode("ascii")


class TestCliUnencodableOutput:
    """F-RE-01: a finished solve is printed escaped and still saved."""

    def test_non_ascii_solution_is_escaped_not_lost(self, monkeypatch, tmp_path):
        save = tmp_path / "out.txt"
        code, printed = _run_main(
            monkeypatch, ["--save", str(save)], "Café → ok", _a2026_11_05_trace_info()
        )
        assert code == 0
        assert "Caf\\xe9 \\u2192 ok" in printed
        assert "Café → ok" in save.read_text(encoding="utf-8")


class TestQuietPrintsTheFormattedOutput:
    """F-RE-09: --quiet prints the stripped solution through the one formatter."""


class TestJsonDumpsSafety:
    """Every reasoning writer that emits context out of the process (LLM
    prompt, CLI stdout, saved results file) serializes through the shared
    redacting hook, never `default=str`.
    """

    def test_cli_json_output_redacts_an_objects_str(self):

        class Leaky:
            def __str__(self):
                return "password=hunter2"

        text = _format_json_output("done", {"summary": Leaky()})
        assert "hunter2" not in text
        assert "<redacted:Leaky>" in text

    def test_saved_results_file_redacts_an_objects_str(self, tmp_path):
        from fsm_llm.reasoning.__main__ import _save_as_json

        class Leaky:
            def __str__(self):
                return "password=hunter2"

        target = tmp_path / "results.json"
        _save_as_json(target, "problem", "solution", {"leak": Leaky()})
        written = target.read_text(encoding="utf-8")
        assert "hunter2" not in written
        assert "<redacted:Leaky>" in written
