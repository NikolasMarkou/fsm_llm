"""
Unit tests for the fsm_llm.core.visualize package (the old fsm_llm.visualizer).

Tests cover:
- visualize_fsm_ascii: basic FSM, multi-state FSM, different styles
- generate_enhanced_ascii_diagram: diagram generation
- sort_states_logically: ordering guarantees
- build_state_boxes: box generation
- Output is always a non-empty string containing state names
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from fsm_llm.core.visualize import visualize_fsm_ascii
from fsm_llm.core.visualize.cli import main_cli
from tests.test_fsm_llm.support import _cli_capture

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _linear_fsm_data():
    """Simple linear FSM: start -> end."""
    return {
        "name": "LinearFSM",
        "description": "A two-state linear FSM",
        "initial_state": "start",
        "states": {
            "start": {
                "description": "Start state",
                "purpose": "Begin the conversation",
                "transitions": [{"target_state": "end", "description": "Finish"}],
            },
            "end": {
                "description": "End state",
                "purpose": "Terminate",
                "transitions": [],
            },
        },
    }


def _unsorted_terminal_fsm_data():
    """FSM whose terminal states are inserted in NON-alphabetical order.

    Insertion order (zulu, mike, alpha, delta, echo, bravo) deliberately differs from
    alphabetical order so an ordering assertion cannot pass vacuously. All six terminals
    sit at the same depth (1), so nothing but the terminal-tail ordering rule decides
    their relative position.
    """
    terminals = ["zulu", "mike", "alpha", "delta", "echo", "bravo"]
    states = {
        "init": {
            "id": "init",
            "description": "Initialization",
            "purpose": "Fan out",
            "transitions": [
                {"target_state": t, "description": f"Go to {t}"} for t in terminals
            ],
        }
    }
    for t in terminals:
        states[t] = {
            "id": t,
            "description": f"Terminal {t}",
            "purpose": "Finish",
            "transitions": [],
        }
    return {
        "name": "UnsortedTerminalFSM",
        "description": "FSM with several equal-depth terminal states",
        "initial_state": "init",
        "states": states,
    }


def _multi_state_fsm_data():
    """FSM with several states: init -> collect -> process -> done."""
    return {
        "name": "MultiFSM",
        "description": "Multi-state FSM for testing",
        "initial_state": "init",
        "states": {
            "init": {
                "description": "Initialization",
                "purpose": "Set up",
                "transitions": [
                    {"target_state": "collect", "description": "Collect data"}
                ],
            },
            "collect": {
                "description": "Data collection",
                "purpose": "Gather info",
                "required_context_keys": ["user_name"],
                "transitions": [
                    {"target_state": "process", "description": "Process data"}
                ],
            },
            "process": {
                "description": "Processing",
                "purpose": "Crunch numbers",
                "transitions": [
                    {"target_state": "done", "description": "Complete"},
                    {"target_state": "collect", "description": "Need more data"},
                ],
            },
            "done": {
                "description": "Finished",
                "purpose": "Show results",
                "transitions": [],
            },
        },
    }


# ==================================================================
# visualize_fsm_ascii
# ==================================================================


# ==================================================================
# generate_enhanced_ascii_diagram
# ==================================================================


# ==================================================================
# sort_states_logically
# ==================================================================


# ==================================================================
# build_state_boxes
# ==================================================================


# ------------------------------------------------------------------
# Regression: empty / None / whitespace-only text fields (S3)
# ------------------------------------------------------------------


def _reproducer_fsm_data():
    """The exact reproducer dict from findings/prompts-and-tooling.md #2.

    Deliberately a RAW dict: `visualize_fsm_ascii` is an exported public
    function whose input is never routed through the `FSMDefinition` pydantic
    model, so `description`/`purpose` carry no min_length guarantee here.
    """
    return {
        "name": "Test",
        "description": "",
        "initial_state": "s1",
        "states": {"s1": {"id": "s1", "purpose": "p", "transitions": []}},
    }


class TestVisualizeFSMAsciiEmptyTextFields:
    """`visualize_fsm_ascii` must never raise out of the public API.

    These call the exported `visualize_fsm_ascii` directly, NOT the CLI wrapper
    `visualize_fsm_from_file` -- the wrapper is shielded by its own
    try/except, so asserting through it would be verification theatre.

    `style="full"` is the default and the only style that renders the metadata
    section; compact/minimal skip it entirely.
    """


# ==================================================================
# PYTHONHASHSEED determinism (B7 / SC-03)
# ==================================================================

# Rendered in a SUBPROCESS on purpose: PYTHONHASHSEED is read once at interpreter
# startup, so set iteration order cannot be perturbed in-process. The probe imports the
# fixture helper from this very module rather than restating it, so the two can't drift.
_RENDER_PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
from test_visualizer_unit import _unsorted_terminal_fsm_data
from fsm_llm.core.visualize import visualize_fsm_ascii

data = _unsorted_terminal_fsm_data()
sys.stdout.write(
    json.dumps({s: visualize_fsm_ascii(data, style=s) for s in ("full", "compact")})
)
"""


def _render_under_hashseed(seed):
    """Render the unsorted-terminal FSM in a fresh interpreter at a given hash seed."""
    env = dict(os.environ, PYTHONHASHSEED=seed)
    proc = subprocess.run(
        [sys.executable, "-c", _RENDER_PROBE, str(Path(__file__).parent)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


class TestVisualizationIsHashSeedIndependent:
    """Regression: terminal states were ordered by set iteration order (unstable).

    Seeds 0 and 1 were empirically confirmed to produce DIFFERENT output for both
    affected styles before the `sorted()` fix, so this pair is pinned deliberately.
    `style="minimal"` is not covered: it routes through `sort_states_by_depth` and was
    never exposed.
    """


# ------------------------------------------------------------------
# F-04 / SC-16: the CLI must actually PRINT the diagram
# ------------------------------------------------------------------


class TestVisualizeCliEmitsOutput:
    """F-04. `fsm-llm-visualize` exists to print a diagram and printed nothing
    at all -- on success AND on failure -- while still exiting 0/1 "correctly".
    Asserting the exit code alone is satisfied by that strictly worse outcome,
    so these assert that the DIAGRAM itself reaches the user.
    """

    def test_missing_file_names_the_missing_path(self, tmp_path):
        missing = tmp_path / "definitely_absent.json"

        with _cli_capture() as buffer:
            with patch.object(
                sys, "argv", ["fsm-llm-visualize", "--fsm", str(missing)]
            ):
                with pytest.raises(SystemExit) as exc_info:
                    main_cli()

        output = buffer.getvalue()
        assert exc_info.value.code == 1
        assert str(missing) in output, (
            f"the missing path must be named, got: {output!r}"
        )
        assert "not found" in output


class TestVisualizeSurvivesAnUnencodableStdout:
    """The default diagram is box drawing. A stdout that cannot encode it (a
    redirected Windows stdout is cp1252, a pipe under a legacy locale likewise)
    must get the diagram as `\\uXXXX` text through the shared
    `cli_support.escape_unencodable_output`, not a UnicodeEncodeError."""


# ------------------------------------------------------------------
# F-17 / SC-18: the STATES section must render an intact box
# ------------------------------------------------------------------

_SECTION_END = "└" + "─" * 60 + "┘"


def _states_section_lines(output):
    """Return the STATES section's lines, header and footer included.

    Args:
        output: a full `style="full"` render.

    Returns:
        The contiguous block from the "STATES" title row through the
        section's closing border.
    """
    lines = output.split("\n")
    start = next(i for i, line in enumerate(lines) if " STATES " in line)
    end = next(i for i, line in enumerate(lines[start:], start) if line == _SECTION_END)
    return lines[start : end + 1]


# Glyphs that OPEN and CLOSE a box at the start of a line. Nested per-state boxes
# inside the STATES section start with the section's own "│", so they are never
# mistaken for a top-level box here.
_BOX_OPENERS = ("┌", "╭", "┏", "╔")
_BOX_CLOSERS = ("└", "╰", "┗", "╚")
# Horizontal run glyphs that may appear BETWEEN a border line's two corners.
_BOX_HORIZONTALS = set("─═━")
# Width of every top-level SECTION box: "┌" + 60 * "─" + "┐".
_SECTION_WIDTH = 62


def _is_border_line(line, corners):
    """True if `line` is a pure box border: a corner, a horizontal run, a corner.

    The flow diagram draws arrows with the SAME glyphs that open boxes
    (`╔═══> state`, `┗━━━> tail`), so "starts with ╔" is not sufficient — a
    border line must contain nothing but box-drawing characters.
    """
    return (
        len(line) >= 2
        and line.startswith(corners)
        and set(line[1:-1]) <= _BOX_HORIZONTALS
        and not line[-1].isalnum()
    )


def _bordered_boxes(output):
    """Split a render into every complete top-level box it contains.

    Unlike `_states_section_lines`, this does NOT privilege one section — it
    returns every box in the document so an alignment claim can be checked
    against the whole render rather than against the one box a fix touched.

    Args:
        output: a full render at any style.

    Returns:
        List of boxes, each a list of lines from its opening border through its
        closing border inclusive.
    """
    boxes = []
    current = None
    for line in output.split("\n"):
        if current is None:
            if _is_border_line(line, _BOX_OPENERS):
                current = [line]
        else:
            current.append(line)
            if _is_border_line(line, _BOX_CLOSERS):
                boxes.append(current)
                current = None
    return boxes


def _long_id_fsm_data():
    """FSM whose ids, purpose and required keys all overflow the box."""
    long_id = "overflowing_state_identifier_" + "x" * 71  # exactly 100 chars
    assert len(long_id) == 100
    return long_id, {
        "name": "OverflowFSM",
        "initial_state": long_id,
        "states": {
            long_id: {
                "id": long_id,
                "description": "d " * 60,
                "purpose": "p " * 80,
                "required_context_keys": ["k" * 90, "another_very_long_key" * 3],
                "transitions": [{"target_state": "tail", "description": "go"}],
            },
            "tail": {"id": "tail", "description": "end", "transitions": []},
        },
    }


class TestStatesSectionBoxIntegrity:
    """F-17. `build_states_section` baked a literal "│ " into the state-id line
    and then wrapped that line in the box border AGAIN, so every state box in the
    default `full` style rendered a doubled glyph ("║│ greeting"). It also never
    truncated its content, unlike `build_state_boxes`, so a long id, purpose or
    required-keys list pushed the right border out of alignment.
    """


class TestWholeRenderBoxAlignment:
    """SC-18 says "a 100-char state id does not break box alignment" — about the
    RENDER, not about one section. The original pinning test measured only the
    STATES section (the box step 14 touched) via `_states_section_lines`, so the
    suite stayed green while `build_metadata_section` emitted a 119-char row,
    `build_transitions_section` a 127-char row, and `build_persona_section` a
    stray 58-char spacer, all against the same 62-char border. These tests
    measure EVERY bordered row of the WHOLE document instead, so a fix applied to
    one section builder and not its twins cannot pass.
    """


# ------------------------------------------------------------------
# D-019 / fresh-audit-sweep.md finding #12: build_fancy_header computed its
# own width from `max(60, len(name) + 10)`, growing wider than every sibling
# 60-col section box (METADATA/STATES/TRANSITIONS/PERSONA) for a name over
# ~50 chars -- and never truncated a name that still did not fit.
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# F-18 / SC-19: a missing `initial_state` must say so
# ------------------------------------------------------------------


class TestMissingInitialStateIsDiagnosable:
    """F-18. An `initial_state` absent from `states` surfaced as a bare
    `KeyError('start')`, which `visualize_fsm_from_file`'s broad `except Exception`
    rendered as the useless `"Error: 'start'"` -- a single-quoted key name with no
    hint of which field was wrong.
    """

    def test_a_well_formed_fsm_is_unaffected(self):
        """Over-correction guard: the new check must not reject valid input."""
        for style in ("full", "compact", "minimal"):
            output = visualize_fsm_ascii(_multi_state_fsm_data(), style=style)
            assert "init" in output


# ------------------------------------------------------------------
# G-18 / SC-17: a dangling `target_state` must say so
# ------------------------------------------------------------------


def _dangling_target_fsm_data():
    return {
        "name": "Dangling",
        "initial_state": "a",
        "states": {
            "a": {
                "id": "a",
                "description": "first",
                "transitions": [
                    {"target_state": "nowhere", "description": "goes away"}
                ],
            },
        },
    }


class TestDanglingTransitionTargetIsDiagnosable:
    """G-18. A `target_state` absent from `states` surfaced as a bare
    `KeyError('nowhere')` from `calculate_depths`, which
    `visualize_fsm_from_file`'s broad `except Exception` rendered as the useless
    `"Error: 'nowhere'"`.

    The motivating framing ("the validator passes input the visualizer crashes on")
    is a GHOST -- both `FSMValidator` and pydantic Stage 0 reject this shape as an
    ERROR. The real gap is that the visualizer is a separate entry point that never
    consults either. See decisions.md D-013.
    """

    def test_a_well_formed_fsm_is_unaffected(self):
        """Over-correction guard: the new check must not reject valid input, including
        the self-loops and back-edges the other fixtures in this file rely on.
        """
        for fixture in (
            _multi_state_fsm_data,
            _linear_fsm_data,
            _unsorted_terminal_fsm_data,
        ):
            for style in ("full", "compact", "minimal"):
                assert visualize_fsm_ascii(fixture(), style=style)


class TestTruncationIsVisibleAndUnambiguous:
    """D-033. D-028 bought alignment with a silent head-only slice, and for rows
    carrying a state id that is worse than a ragged box: two DISTINCT states
    sharing a long prefix rendered byte-identically in the TRANSITIONS graph,
    with no marker that anything had been cut. Reading which state goes where is
    the entire purpose of that section.
    """

    _A = "checkout_payment_authorization_pending_manual_review_ALPHA"
    _B = "checkout_payment_authorization_pending_manual_review_BRAVO"

    def _same_prefix_fsm(self):
        return {
            "name": "AmbiguityFSM",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "d",
                    "purpose": "p",
                    "transitions": [
                        {"target_state": self._A, "description": "to alpha"},
                        {"target_state": self._B, "description": "to bravo"},
                    ],
                },
                self._A: {
                    "id": self._A,
                    "description": "d",
                    "purpose": "p",
                    "transitions": [],
                },
                self._B: {
                    "id": self._B,
                    "description": "d",
                    "purpose": "p",
                    "transitions": [],
                },
            },
        }

    def test_two_same_prefix_states_do_not_render_identically(self, subtests):
        """The defect, stated directly. Under a head-only slice both ids became
        `...pending_manual_review` and the diagram showed one node where the FSM
        has two."""
        for style in ["full", "compact", "minimal"]:
            with subtests.test(style=style):
                output = visualize_fsm_ascii(self._same_prefix_fsm(), style=style)

                rows = [
                    line
                    for line in output.splitlines()
                    if line.startswith("│ ") and "review" in line
                ]
                duplicates = {row for row in rows if rows.count(row) > 1}
                assert not duplicates, (
                    f"style={style!r}: distinct states render as identical rows, so the "
                    f"diagram is ambiguous:\n" + "\n".join(sorted(duplicates))
                )

    def test_both_distinguishing_suffixes_survive(self, subtests):
        """Stronger than 'the rows differ': the part that actually tells the two
        states apart must be present, not merely some incidental difference."""
        for style in ["full", "compact", "minimal"]:
            with subtests.test(style=style):
                output = visualize_fsm_ascii(self._same_prefix_fsm(), style=style)

                for marker in ("ALPHA", "BRAVO"):
                    assert marker in output, (
                        f"style={style!r}: {marker} appears nowhere, so the reader "
                        "cannot tell the two states apart at all"
                    )

    def test_shortening_leaves_a_visible_marker(self):
        """A truncation the reader cannot see is a truncation the reader will
        mistake for the whole id."""
        output = visualize_fsm_ascii(self._same_prefix_fsm(), style="full")
        assert "…" in output, "content was shortened with no ellipsis marker"


# ==================================================================
# D-002 / fresh-audit-sweep.md finding #1: build_state_boxes never got the
# D-033 ellipsis fix
# ==================================================================

# A common prefix long enough that BOTH the "┃ " lead-in and the trailing
# " (TERMINAL)" label survive a bare `[: box_width - 1]` == 59-character head
# slice before the divergent tail (ALPHA/BRAVO) is ever reached. box_width is
# capped at 60 (visualizer.py:1218) no matter how long the state id itself is.
_STATE_DIAGRAM_PREFIX = (
    "checkout_payment_authorization_pending_manual_review_workflow_stage_"
)
_STATE_DIAGRAM_A = _STATE_DIAGRAM_PREFIX + "ALPHA"
_STATE_DIAGRAM_B = _STATE_DIAGRAM_PREFIX + "BRAVO"


def _state_diagram_prefix_collision_fsm_data():
    """Two TERMINAL states sharing a >60-char prefix, diverging only past the
    old bare ``[: box_width - 1]`` cutoff -- the exact shape
    ``findings/fresh-audit-sweep.md`` finding #1 describes for
    ``build_state_boxes``.
    """
    return {
        "name": "StateDiagramPrefixCollisionFSM",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "d",
                "purpose": "p",
                "transitions": [
                    {"target_state": _STATE_DIAGRAM_A, "description": "to alpha"},
                    {"target_state": _STATE_DIAGRAM_B, "description": "to bravo"},
                ],
            },
            _STATE_DIAGRAM_A: {
                "id": _STATE_DIAGRAM_A,
                "description": "d",
                "purpose": "p",
                "transitions": [],
            },
            _STATE_DIAGRAM_B: {
                "id": _STATE_DIAGRAM_B,
                "description": "d",
                "purpose": "p",
                "transitions": [],
            },
        },
    }


def _state_diagram_rows(output):
    """Return the two states' own id rows from the STATE DIAGRAM section.

    Both A and B are TERMINAL (no outgoing transitions), so their box rows
    start with the terminal style's vertical glyph (``"┃ "``), not the
    default ``"│ "`` -- the STATES-section content filter
    ``TestTruncationIsVisibleAndUnambiguous`` uses would not select these
    rows at all; this is a genuinely different renderer (``build_state_boxes``,
    not ``build_states_section``).
    """
    return [
        line
        for line in output.splitlines()
        if line.startswith("┃ ") and "checkout_payment" in line
    ]


class TestStateDiagramBoxTruncationIsVisibleAndUnambiguous:
    """D-002 / fresh-audit-sweep.md finding #1. ``build_state_boxes`` (used
    only by the STATE DIAGRAM section of ``--style full`` output, via
    ``generate_enhanced_ascii_diagram``) never received D-033's ``_fit()``
    truncation fix, even though the D-022 comment at ``visualizer.py:147``
    names it as the mirror site. Drives the PUBLIC ``fsm-llm-visualize`` CLI
    entry point (``main_cli``) end to end -- not a private helper -- per the
    plan's requirement that this reproduce through the real console script.
    """

    def _render_full_style(self, tmp_path):
        path = tmp_path / "prefix_collision.json"
        path.write_text(
            json.dumps(_state_diagram_prefix_collision_fsm_data()), encoding="utf-8"
        )
        with _cli_capture() as buffer:
            with patch.object(
                sys,
                "argv",
                ["fsm-llm-visualize", "--fsm", str(path), "--style", "full"],
            ):
                with pytest.raises(SystemExit) as exc_info:
                    main_cli()
        assert exc_info.value.code == 0
        return buffer.getvalue()

    def test_two_same_prefix_states_do_not_render_identically(self, tmp_path):
        """The defect, stated directly. Under the old bare head slice both ids
        became the identical row ``"┃ checkout_payment_...ow_stage_work┃"``
        and the STATE DIAGRAM showed one node where the FSM has two."""
        output = self._render_full_style(tmp_path)
        rows = _state_diagram_rows(output)
        assert len(rows) == 2, (
            "expected exactly 2 state-id rows in the STATE DIAGRAM section, "
            f"got {len(rows)}:\n" + "\n".join(output.splitlines())
        )
        assert rows[0] != rows[1], (
            "the two states' STATE DIAGRAM rows are byte-identical -- the "
            f"reader cannot tell them apart:\n{rows[0]!r}\n{rows[1]!r}"
        )

    def test_both_distinguishing_suffixes_survive(self, tmp_path):
        """Stronger than 'the rows differ': the part that actually tells the
        two states apart must be present IN THE ROW ITSELF, not merely
        somewhere else in the document (e.g. the untruncated "Connections:"
        list, which always carries the full id and would pass vacuously)."""
        output = self._render_full_style(tmp_path)
        rows = _state_diagram_rows(output)
        assert len(rows) == 2
        assert any("ALPHA" in row for row in rows), (
            "ALPHA appears in neither STATE DIAGRAM row:\n" + "\n".join(rows)
        )
        assert any("BRAVO" in row for row in rows), (
            "BRAVO appears in neither STATE DIAGRAM row:\n" + "\n".join(rows)
        )

    def test_shortening_leaves_a_visible_marker(self, tmp_path):
        """A truncation the reader cannot see is a truncation the reader will
        mistake for the whole id."""
        output = self._render_full_style(tmp_path)
        rows = _state_diagram_rows(output)
        assert any("…" in row for row in rows), (
            "content was shortened with no ellipsis marker in the STATE "
            "DIAGRAM section:\n" + "\n".join(rows)
        )


# ==================================================================
# D-007 / review-iter-1.md WARNING 4: build_states_section's icon-budget
# branch (visualizer.py ~569) never got the D-033/D-002 _fit() fix either.
# ==================================================================


class TestStatesSectionIconBudgetTruncationIsVisible:
    """The icon-budget branch of ``build_states_section`` pre-sliced
    ``state_line`` with a bare ``state_line[:body]`` BEFORE ``_states_box_row``'s
    own ``_fit()`` call ever saw it -- by the time ``_fit`` ran, the content was
    already exactly ``width`` chars long, so ``_fit`` was a no-op. This branch
    only fires when a state carries an icon (``required_context_keys`` triggers
    the ``*`` input icon here), so ``TestTruncationIsVisibleAndUnambiguous``'s
    icon-less fixture never exercised it, and Success Criterion 2 was not met
    for every state shape.
    """

    _A = "checkout_payment_authorization_pending_manual_review_ALPHA"
    _B = "checkout_payment_authorization_pending_manual_review_BRAVO"

    def _same_prefix_fsm_with_icons(self):
        return {
            "name": "IconBudgetAmbiguityFSM",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "d",
                    "purpose": "p",
                    "transitions": [
                        {"target_state": self._A, "description": "to alpha"},
                        {"target_state": self._B, "description": "to bravo"},
                    ],
                },
                self._A: {
                    "id": self._A,
                    "description": "d",
                    "purpose": "p",
                    "required_context_keys": ["some_key"],
                    "transitions": [],
                },
                self._B: {
                    "id": self._B,
                    "description": "d",
                    "purpose": "p",
                    "required_context_keys": ["some_key"],
                    "transitions": [],
                },
            },
        }

    def _states_section_rows(self, output):
        """The STATES-section content rows for A/B. A/B have no outgoing
        transitions, so they render as TERMINAL states whose box vertical
        glyph is ``"┃"`` nested inside the section's own ``"│ "`` border --
        distinct from the TRANSITIONS section's plain ``"│ "`` rows and from
        ``build_state_boxes``' STATE DIAGRAM rows (which start with a bare
        ``"┃ "``, no section border, and are a different renderer)."""
        return [
            line
            for line in output.splitlines()
            if line.startswith("│ ┃") and "review" in line
        ]

    def test_both_distinguishing_suffixes_survive(self):
        """Stronger than 'the rows differ': the part that actually tells the
        two states apart must be present in the row itself."""
        output = visualize_fsm_ascii(self._same_prefix_fsm_with_icons(), style="full")
        rows = self._states_section_rows(output)
        assert len(rows) == 2
        assert any("ALPHA" in row for row in rows), (
            "ALPHA appears in neither STATES-section row:\n" + "\n".join(rows)
        )
        assert any("BRAVO" in row for row in rows), (
            "BRAVO appears in neither STATES-section row:\n" + "\n".join(rows)
        )

    def test_shortening_leaves_a_visible_marker(self):
        """A truncation the reader cannot see is a truncation the reader will
        mistake for the whole id."""
        output = visualize_fsm_ascii(self._same_prefix_fsm_with_icons(), style="full")
        rows = self._states_section_rows(output)
        assert any("…" in row for row in rows), (
            "content was shortened with no ellipsis marker in the STATES "
            "section icon-budget branch:\n" + "\n".join(rows)
        )


# ------------------------------------------------------------------
# Graph data, Mermaid and DOT export, `--format`
# ------------------------------------------------------------------

import re

import fsm_llm
from fsm_llm.core import visualize as visualizer
from fsm_llm.core.visualize import (
    FSMGraph,
    FSMGraphEdge,
    FSMGraphNode,
    build_fsm_graph,
    to_dot,
    to_mermaid,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _claude_md_example_fsm() -> dict:
    """The FSM definition example of the root ``AGENTS.md``, read from the file."""
    text = (_REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    blocks = [
        block
        for block in re.findall(r"```json\n(.*?)```", text, re.DOTALL)
        if '"initial_state"' in block
    ]
    assert len(blocks) == 1, "root AGENTS.md must hold exactly one FSM example"
    return json.loads(blocks[0])


def _tricky_fsm_data() -> dict:
    """Four states in one FSM: a self-loop, two terminal states, a state id
    with a space and a hyphen, one that is a Mermaid keyword (``end``), one
    that equals a generated alias (``state_1``), a label with quotes, a
    newline and ``: ; # < >``, a label with a backslash, and a transition
    with neither description nor priority."""
    return {
        "name": 'Tricky "FSM"',
        "description": "Export edge cases",
        "initial_state": "intake",
        "states": {
            "intake": {
                "description": "Collect the request",
                "purpose": "Route it",
                "transitions": [
                    {
                        "target_state": "my state-1",
                        "description": 'Say "hi":\n next; #1 <b>',
                        "priority": 5,
                    },
                    {
                        "target_state": "intake",
                        "description": "again",
                        "priority": 20,
                    },
                    {"target_state": "end"},
                    {
                        "target_state": "state_1",
                        "description": "back\\slash",
                        "priority": 0,
                    },
                ],
            },
            "my state-1": {
                "description": "Needs quoting",
                "purpose": "Review",
                "transitions": [{"target_state": "end", "description": "done"}],
            },
            "end": {"description": "Done", "purpose": "Stop", "transitions": []},
            "state_1": {"description": "Rejected", "purpose": "Stop"},
        },
    }


_DOT_STRING = r'"(?:[^"\\\n]|\\.)*"'
_DOT_STATEMENT = re.compile(
    rf"    (?:rankdir=LR"
    rf"|{_DOT_STRING}(?: \[shape=(?:point|doublecircle)\])?"
    rf"|{_DOT_STRING} -> {_DOT_STRING}(?: \[label={_DOT_STRING}\])?);\Z"
)
_MERMAID_STATEMENT = re.compile(
    r"    (?:state \"(?P<display>[^\"\n]*)\" as \w+"
    r"|(?:\[\*\]|\w+) --> (?:\[\*\]|\w+)(?: : (?P<label>.+))?)\Z"
)


def _assert_well_formed_dot(text: str) -> None:
    lines = text.split("\n")
    assert re.fullmatch(rf"digraph {_DOT_STRING} \{{", lines[0]), lines[0]
    assert lines[-1] == "}"
    for line in lines[1:-1]:
        assert _DOT_STATEMENT.match(line), f"not a DOT statement: {line!r}"


def _assert_well_formed_mermaid(text: str) -> None:
    lines = text.split("\n")
    assert lines[0] == "stateDiagram-v2"
    for line in lines[1:]:
        match = _MERMAID_STATEMENT.match(line)
        assert match, f"not a state-diagram statement: {line!r}"
        free_text = match.group("display") or match.group("label") or ""
        leftover = re.sub(r"#\w+;", "", free_text)
        assert not set(leftover) & set('"#;:<>'), f"unescaped text in {line!r}"


class TestFsmGraph:
    """`build_fsm_graph`: the one graph of an FSM definition (D-018)."""

    def test_claude_md_example(self):
        graph = build_fsm_graph(_claude_md_example_fsm())

        assert graph.name == "MyBot"
        assert graph.initial_state == "start"
        assert graph.nodes == (
            FSMGraphNode(
                id="start",
                description="Brief state description",
                purpose="What should be accomplished",
                is_initial=True,
                is_terminal=False,
            ),
            FSMGraphNode(
                id="next",
                description="Terminal state",
                purpose="Wrap up the conversation",
                is_initial=False,
                is_terminal=True,
            ),
        )
        assert graph.edges == (
            FSMGraphEdge(
                source="start",
                target="next",
                description="When this transition should fire",
                priority=100,
            ),
        )

    def test_input_is_not_mutated(self):
        data = _tricky_fsm_data()
        before = json.dumps(data, sort_keys=True)
        build_fsm_graph(data)

        assert json.dumps(data, sort_keys=True) == before

    def test_public_names_are_exported(self):
        for name in (
            "FSMGraph",
            "FSMGraphNode",
            "FSMGraphEdge",
            "build_fsm_graph",
            "to_mermaid",
            "to_dot",
        ):
            assert name in fsm_llm.__all__
            assert getattr(fsm_llm, name) is getattr(visualizer, name)


class TestMermaidExport:
    def test_claude_md_example(self):
        assert to_mermaid(build_fsm_graph(_claude_md_example_fsm())) == (
            "stateDiagram-v2\n"
            "    [*] --> start\n"
            "    start --> next : P100 When this transition should fire\n"
            "    next --> [*]"
        )

    def test_renderer_reads_only_the_graph(self):
        graph = FSMGraph(
            name="Hand built",
            initial_state="a",
            nodes=(
                FSMGraphNode(id="a", is_initial=True),
                FSMGraphNode(id="b", is_terminal=True),
            ),
            edges=(FSMGraphEdge(source="a", target="b", priority=7),),
        )

        assert to_mermaid(graph) == (
            "stateDiagram-v2\n    [*] --> a\n    a --> b : P7\n    b --> [*]"
        )
        assert to_mermaid(graph) == to_mermaid(graph)


class TestDotExport:
    def test_claude_md_example(self):
        text = to_dot(build_fsm_graph(_claude_md_example_fsm()))

        assert text == (
            'digraph "MyBot" {\n'
            "    rankdir=LR;\n"
            '    "__start__" [shape=point];\n'
            '    "start";\n'
            '    "next" [shape=doublecircle];\n'
            '    "__start__" -> "start";\n'
            '    "start" -> "next" [label="P100 When this transition should fire"];\n'
            "}"
        )
        _assert_well_formed_dot(text)

    def test_renderer_reads_only_the_graph(self):
        graph = FSMGraph(
            name="G",
            initial_state="a",
            nodes=(FSMGraphNode(id="a", is_initial=True, is_terminal=True),),
            edges=(),
        )

        assert to_dot(graph) == (
            'digraph "G" {\n'
            "    rankdir=LR;\n"
            '    "__start__" [shape=point];\n'
            '    "a" [shape=doublecircle];\n'
            '    "__start__" -> "a";\n'
            "}"
        )


class TestVisualizeFormatFlag:
    """`fsm-llm-visualize --format ascii|mermaid|dot` through `main_cli`."""

    @staticmethod
    def _run(tmp_path, data, *flags):
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with _cli_capture() as buffer:
            with patch.object(
                sys, "argv", ["fsm-llm-visualize", "--fsm", str(path), *flags]
            ):
                with pytest.raises(SystemExit) as exc_info:
                    main_cli()
        return exc_info.value.code, buffer.getvalue()


def _state(sid: str, targets: tuple[str, ...] = (), **extra) -> dict:
    state = {"id": sid, "description": f"d {sid}", "purpose": f"p {sid}"}
    if targets:
        state["transitions"] = [
            {"target_state": t, "description": f"to {t}", "priority": 100}
            for t in targets
        ]
    state.update(extra)
    return state


def _fsm(initial: str, **states: tuple[str, ...]) -> dict:
    return {
        "name": "T",
        "description": "d",
        "initial_state": initial,
        "states": {sid: _state(sid, tg) for sid, tg in states.items()},
    }


def _write(tmp_path: Path, data, name: str = "f.json") -> str:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


class TestMaximumPathLength:
    """F-HV-02: the METADATA row is the longest path, not the shallowest depth
    of the deepest terminal."""

    @staticmethod
    def _row(fsm: dict) -> str:
        out = visualize_fsm_ascii(fsm, "full")
        (row,) = [ln for ln in out.splitlines() if "Maximum Path Length" in ln]
        return row.strip("│ ").strip()


class TestStyleIsValidated:
    """F-HV-06: ``style`` is refused like ``output_format``."""


class TestMalformedInputHasOneExitContract:
    """F-HV-07: the same malformed input fails in every style."""

    @staticmethod
    def _bad_condition_keys() -> dict:
        fsm = _fsm("a", a=("b",), b=())
        fsm["states"]["a"]["transitions"][0]["conditions"] = [
            {"description": "c", "requires_context_keys": [1]}
        ]
        return fsm

    @staticmethod
    def _bad_state_keys() -> dict:
        fsm = _fsm("a", a=("b",), b=())
        fsm["states"]["a"]["required_context_keys"] = [1, 2]
        return fsm


class TestOneRawFsmJsonReader:
    """F-HV-08: one reader (UTF-8, object check) for loader, validator, visualizer."""


class TestBuildFsmGraphRefusesMalformedShapes:
    """Review concern 6: the documented ``ValueError``, not ``AttributeError``."""


class TestAsciiStylesRefuseNonTextFields:
    """Plan 0bcc06f1 step 4: every style refuses the same non-text field."""

    @staticmethod
    def _definition(**overrides) -> dict:
        data = {
            "name": "n",
            "initial_state": "a",
            "states": {
                "a": {
                    "description": "first",
                    "purpose": "start",
                    "transitions": [{"target_state": "b", "description": "go"}],
                },
                "b": {"description": "last", "purpose": "end"},
            },
        }
        data.update(overrides)
        return data

    @staticmethod
    def _poisoned(where: str) -> tuple[dict, str]:
        data = TestAsciiStylesRefuseNonTextFields._definition()
        if where in ("description", "purpose", "persona"):
            data[where] = 123
            return data, f"'{where}' of the definition must be text, got int"
        if where.startswith("state_"):
            field = where.removeprefix("state_")
            data["states"]["a"][field] = 123
            return data, f"'{field}' of state 'a' must be text, got int"
        data["states"]["a"]["transitions"][0]["description"] = 123
        return data, "'description' of a transition of state 'a' must be text, got int"


def _three_state_fsm() -> dict:
    """``a -> b, c, a`` (the last edge is a self-loop), ``b -> c, a`` (the last edge is
    a backward edge), ``c`` terminal."""

    def state(state_id, targets=()):
        data = {
            "id": state_id,
            "description": "d",
            "purpose": "p",
            "response_instructions": "hi",
        }
        if targets:
            data["transitions"] = [
                {"target_state": t, "description": f"to {t}", "priority": p}
                for t, p in targets
            ]
        return data

    return {
        "name": "Connectors",
        "description": "d",
        "initial_state": "a",
        "persona": "p",
        "states": {
            "a": state("a", [("b", 1), ("c", 2), ("a", 3)]),
            "b": state("b", [("c", 1), ("a", 2)]),
            "c": state("c"),
        },
    }


class TestTreeConnectorClosesTheLastDrawnEdge:
    """Audit A16: the closing connector was chosen from the raw target list, before the
    self-loops and backward edges the style leaves out, so the last DRAWN edge of a state
    kept the open connector."""

    @staticmethod
    def _compact_edges() -> list[str]:
        lines = visualize_fsm_ascii(_three_state_fsm(), style="compact").splitlines()
        return [
            line.strip().split(":")[0]
            for line in lines
            if line.lstrip().startswith(("├─", "└─"))
        ]
