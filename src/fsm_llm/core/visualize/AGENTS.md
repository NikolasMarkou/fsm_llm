# visualize

Path: `src/fsm_llm/core/visualize`
Purpose: Render an FSM definition as ASCII art, Mermaid or Graphviz DOT, and provide the one graph model (`FSMGraph`) of a definition.

## Scope

- In: the graph model and its builder, the Mermaid and DOT exporters, the three-style ASCII renderer, the `fsm-llm-visualize` console script.
- Out: FSM validation (`fsm_llm.core.verify`), FSM execution, template expansion, any model call. A file is read raw with `fsm_llm.core.loaders.read_json_object`; no loader expansion or `FSMDefinition` validation runs on it.
- Part of the layer package `fsm_llm.core`, the bottom layer: it may import `core` and kernel modules (`constants`, `logging`, `cli_support`), never `engine`, `llm` or a subpackage.
- `import fsm_llm` loads this package and re-exports `FSMGraph`, `FSMGraphEdge`, `FSMGraphNode`, `build_fsm_graph`, `to_dot`, `to_mermaid`, `visualize_fsm_ascii`, `visualize_fsm_from_file`.

## Architecture

```mermaid
flowchart TD
    cli["cli.main_cli / cli.main"] --> file["cli.visualize_fsm_from_file"]
    file -->|read_json_object| raw["raw dict"]
    raw -->|output_format ascii| ascii["ascii_render.visualize_fsm_ascii"]
    raw -->|mermaid or dot| build["graph.build_fsm_graph"]
    ascii --> checks["shapes._require_* checks"]
    build --> checks
    ascii --> layout["ascii_layout: build_graph_representation, boxes, ordering"]
    ascii --> styles["ascii_styles: enhanced / compact / minimal generators"]
    styles --> layout
    build --> fg["FSMGraph"]
    fg --> mermaid["graph.to_mermaid"]
    fg --> dot["graph.to_dot"]
```

Two independent graph representations exist:

- `graph.FSMGraph`: pydantic, untruncated, carries priority, kind and role. Read by Mermaid, DOT and code outside this package.
- `ascii_layout.build_graph_representation`: `(dict[str, list[(target, description, required_keys)]], state_metrics)`. Used by the ASCII renderer only.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Import surface, static `__all__` | Private helpers and ASCII building blocks are imported from their defining module |
| `shapes.py` | Malformed-input checks (`_require_definition_shapes`, `_require_text_fields`, `_require_initial_state`, `_require_valid_transition_targets`), `_one_line`, `_role_tag`, `_is_terminal`, `_transitions_of`, `_key_list`, `_known_states_hint`, `_DEFAULT_NAME` | `_role_tag` is the one place the `[role: name]` mark is spelled |
| `graph.py` | `FSMGraphNode`, `FSMGraphEdge`, `FSMGraph`, `build_fsm_graph`, `to_mermaid`, `to_dot`, `OUTPUT_FORMATS` | `_GRAPH_EXPORTERS` maps format name to exporter; `OUTPUT_FORMATS` is derived from it |
| `ascii_render.py` | `visualize_fsm_ascii`, `build_fancy_header`, `build_metadata_section`, `build_persona_section`, `build_states_section`, `build_transitions_section`, `build_legend` | `full` adds metadata, persona (if set), states and transitions sections; `compact` adds a one-line persona box; both then print a STATE DIAGRAM title box and the legend before the generator output; `minimal` has only an `FSM: <name>` line and no legend section (its generator in `ascii_styles.py` ends with a legend line) |
| `ascii_styles.py` | `generate_enhanced_ascii_diagram`, `generate_compact_ascii_diagram`, `generate_minimal_ascii_diagram` | `full` style uses the enhanced generator |
| `ascii_layout.py` | `BOX_STYLES`, `ARROW_STYLES`, `ICONS`, `ASCII_STYLES`, `_fit`, row helpers, `calculate_depths`, `find_longest_path`, sorting, `build_state_boxes`, `detect_loops` | Row helpers and inner-width constants live here; section borders and title rows are built inline in `ascii_render.py` |
| `cli.py` | `visualize_fsm_from_file`, `main`, `main_cli` | `main_cli` is the console script target in `pyproject.toml` |

## Public interface

```python
build_fsm_graph(fsm: FSMDefinition | dict[str, Any]) -> FSMGraph   # raises ValueError
to_mermaid(graph: FSMGraph) -> str                                 # pure, no trailing newline
to_dot(graph: FSMGraph) -> str                                     # pure, no trailing newline
visualize_fsm_ascii(fsm_data: dict[str, Any], style: str = "full") -> str   # raises ValueError
visualize_fsm_from_file(json_file: str, style: str = "full", *, output_format: str = "ascii") -> str
ASCII_STYLES = ("full", "compact", "minimal")
OUTPUT_FORMATS = ("ascii", "mermaid", "dot")
```

`cli.main(fsm_path, style="full", *, output_format="ascii") -> int` prints the diagram to stdout and returns `CLI_EXIT_OK`, or logs the error and returns `CLI_EXIT_FAILURE`. `cli.main_cli()` parses arguments and calls `sys.exit(main(...))`.

CLI: `fsm-llm-visualize --fsm/-f PATH [--style/-s full|compact|minimal] [--format ascii|mermaid|dot]`. `fsm-llm --mode visualize` (`src/fsm_llm/__main__.py`) also calls `cli.main`.

Known consumers outside the package: `src/fsm_llm/monitor/server/routes_visualize.py` (`build_fsm_graph`), `src/fsm_llm/synthesis/compile_primitives.py` (`build_fsm_graph`, `to_mermaid`), `src/fsm_llm/meta/design/show.py` (`visualize_fsm_ascii`).

## Data shapes

All three models are frozen pydantic models:

- `FSMGraphNode`: `id: str`, `description: str = ""`, `purpose: str = ""`, `is_initial: bool = False`, `is_terminal: bool = False`, `kind: str = "conversation"`, `role: str | None = None`.
- `FSMGraphEdge`: `source: str`, `target: str`, `description: str = ""`, `priority: int` (a transition with no priority gets the `Transition` model default).
- `FSMGraph`: `name: str`, `initial_state: str`, `nodes: tuple[FSMGraphNode, ...]`, `edges: tuple[FSMGraphEdge, ...]`, in definition order.

`kind` is the first spec returned by `core.state_kinds.raw_kinds(state)` (a kind whose config field holds a dict), else `conversation`. No renderer draws it.

Output conventions:

- Mermaid: `[*]` points to the initial state, terminal states point to `[*]`, edge label `P<priority> <description>`, a role is a `<id> : <text>` line whose text goes through `_mermaid_text`, so the `:` of the tag is escaped and the output is `start : [role#58; r]`. Label text is escaped with Mermaid entity codes (`# ; : " < >`). Non-identifier ids and keywords (`_MERMAID_KEYWORDS`) get an alias `state_<index>` (with `_` appended until unused).
- DOT: `rankdir=LR`, a `point` node (`__start__`, made unique) points to the initial state, terminals are `shape=doublecircle`, a role is a second label line, all ids are quoted.
- ASCII: top-level section boxes are 62 columns (`_SECTION_BOX_INNER_WIDTH = 58`); STATES mini boxes use `_STATES_BOX_INNER_WIDTH = 56`; icons are `*` input, `+` branching, `o` merge, `#` required key.

## Invariants and constraints

- `build_fsm_graph` is the one definition of an FSM's graph for exporters and the monitor (`# DECISION .../D-018` in `graph.py`). Do not build nodes and edges from a definition elsewhere, do not derive them from `build_graph_representation`, and do not truncate text in it.
- Terminal means no transitions (`shapes._is_terminal`). `"transitions": null` reads as none; a falsy non-list such as `{}` or `""` is refused.
- Input checks run before any graph walk: `_require_definition_shapes`, `_require_initial_state`, `_require_valid_transition_targets` (every state, reachable or not). The ASCII renderer also runs `_require_text_fields`. Do not move these into a section builder: `calculate_depths` runs first for every style and would raise a bare `KeyError`.
- Do not wire `FSMValidator` into the renderers (anchor in `shapes._require_valid_transition_targets`).
- Content rows that pad variable text go through `_section_box_row` (section boxes and the compact persona row), `_states_box_row` (STATES mini boxes) or `_box_row` (most rows of a STATE DIAGRAM state box). All three shorten over-long text with `_fit` (middle elision, keeps the tail). Do not add per-row `.ljust(N)` literals for such a row and do not replace `_fit` with a head slice.
- End shortening with `[...]` (`textwrap.shorten`) is separate from `_fit`: the compact persona text is shortened that way before it reaches `_section_box_row`, and so are purposes and transition descriptions in `generate_compact_ascii_diagram` (unboxed lines).
- Not every bordered row uses those helpers. Built inline: all top, bottom and `├` border lines; the two header rows of `build_fancy_header` (the name is passed through `_fit` first), the METADATA, PERSONA, STATES, TRANSITIONS and STATE DIAGRAM title rows and the persona label rows (`"│" + text.center(...) + "│"`, and `.center` never shortens); the separator row under the id row in `ascii_layout.build_state_boxes`. A new inline row must get its width right by itself.
- The header box stays 60 wide inside; a long name is elided, the box never grows (anchor in `build_fancy_header`).
- Terminal states are sorted with `sorted()` in `sort_states_logically`; iterating the set would make output depend on `PYTHONHASHSEED`.
- A state with no role adds no byte to any output.
- `find_longest_path` is exact on acyclic graphs and a lower bound with loops. It is iterative.
- The diagram goes to stdout with `print`; errors go to the logger (stderr). `cli.main` calls `enable_library_logging()` and `escape_unencodable_output()` (for a cp1252 stdout); keep both.
- `cli_support` is imported inside `cli.main`, not at module level, so `import fsm_llm` does not load it.

## Dependencies

- `fsm_llm.core.definitions`: `FSMDefinition`, `Transition` (default priority).
- `fsm_llm.core.state_kinds`: `CONVERSATION`, `raw_kinds`.
- `fsm_llm.core.loaders.read_json_object`: reads the JSON file.
- `fsm_llm.constants`: `CLI_EXIT_OK`, `CLI_EXIT_FAILURE`. `fsm_llm.logging`: `logger`, `enable_library_logging`, `setup_cli_logging`. `fsm_llm.cli_support`: `escape_unencodable_output`.
- External: pydantic (graph models). Everything else is the standard library.

## Failure modes

- Unknown style, non-mapping `states`/state/transition/condition, non-string key lists, non-text `description`/`purpose`/`persona` (ASCII), missing or non-text `initial_state`, missing or non-text `target_state`: `ValueError` from `visualize_fsm_ascii`. `build_fsm_graph` raises `ValueError` for shape, initial-state and target errors, and pydantic's `ValidationError` (a `ValueError`) for wrongly typed node or edge fields.
- `visualize_fsm_from_file` catches every exception and returns text starting with `Error:` (missing file, invalid JSON, invalid definition, unknown `output_format`). `cli.main` detects failure by that prefix.
- An argparse usage error (bad `--style` or `--format`) exits 2.

## Working here

- New output format based on the graph: write a `to_<fmt>(graph: FSMGraph) -> str` in `graph.py` and add it to `_GRAPH_EXPORTERS`; `OUTPUT_FORMATS` and the CLI `--format` choices follow.
- New ASCII style: add the name to `ASCII_STYLES`, a generator in `ascii_styles.py` and a branch in `visualize_fsm_ascii`. `--style` choices in `cli.py` and `src/fsm_llm/__main__.py` read `ASCII_STYLES`.
- A new public name goes in `__init__.py` `__all__`; the public API snapshot is checked by `tests/test_fsm_llm_regression/test_api_snapshot.py` (regenerate with `make api-snapshot`).
- Output of all three ASCII styles, Mermaid and DOT is pinned by sha256 in `tests/test_fsm_llm/test_visualizer_golden.py`. Update a hash only for a deliberate output change and record it in `CHANGELOG.md`.
- Read the `# DECISION` anchors in a function before editing it. Tokens of the form `plan-<id>/D-NNN` in `src/` are counted by a regression test, so do not drop or duplicate one in a move.
- Tests, from the repository root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_visualizer_unit.py tests/test_fsm_llm/test_visualizer_golden.py
make lint
make type-check
make lint-imports
```
